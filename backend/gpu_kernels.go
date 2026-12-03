//go:build hip || cuda

// gpu_kernels.go -- the device backends' DeviceAccess (the seam a program's own device
// kernels go through) and the kernels this package carries itself: the tensor
// contractions of tensor.go (tensor_kernels.cu) and the banded eigensolver's rotation
// replay (bandeig_kernels.cu).
//
// The kernels have one source, the CUDA one. The cuda build links the objects nvcc makes
// of it; the hip build links what hipcc makes of AMD HIPIFY's translation
// (<name>.hip.cpp, generated at build time and never edited). Either way the objects must
// exist before `go build`:
//
//	scripts/build_cuda_kernels     # nvcc:               backend/<name>.o
//	scripts/build_hip_kernels      # hipify-perl, hipcc: backend/<name>.hip.o
//
// They are build artifacts (git-ignored). A program that consumes this module from the
// module cache, which is read-only, builds them in a writable copy; see README.md.

package backend

/*
#cgo cuda,!hip LDFLAGS: ${SRCDIR}/tensor_kernels.o ${SRCDIR}/bandeig_kernels.o -L/usr/local/cuda/lib64 -lcudart -lstdc++
#cgo hip CFLAGS: -I/opt/rocm/include -D__HIP_PLATFORM_AMD__
#cgo hip LDFLAGS: ${SRCDIR}/tensor_kernels.hip.o ${SRCDIR}/bandeig_kernels.hip.o -L/opt/rocm/lib -lamdhip64 -lstdc++
#ifdef __HIP_PLATFORM_AMD__
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif
#include <stdlib.h>

// Launchers defined in bandeig_kernels.cu (extern "C").
int bandeig_replay_z_launch(int rows,int ld,int lo,int hi,int threads,
    const unsigned char* kind,const int* col,const double* f1,const double* f2,double* z);
int bandeig_replay_z_par(int rows,int ld,int lo,int hi,int threads,
    const unsigned char* kind,const int* col,const double* f1,const double* f2,double* z);
int bandeig_swap_z_launch(int rows,int ld,int i,int k,double* z);

// Launchers defined in tensor_kernels.cu (extern "C").
int tensor_einsum_launch(int nOuter, int nInner, int hasB,
    const long long* outerDim, const long long* innerDim,
    const long long* oO, const long long* oA, const long long* oB,
    const long long* iA, const long long* iB, double alpha,
    double* out, const double* a, const double* b);
int tensor_unpack_launch(long long n, int cols, long long tsize, long long ld,
    const long long* elem, const int* row, const signed char* sign, const double* y, double* t);
int tensor_pack_launch(long long n, int cols, long long tsize, long long ld,
    const long long* elem, const int* row, const signed char* sign, const double* t, double* out);

// Byte-sized device allocation/copy helpers (this cgo file's own C context; the ones in
// cuda.go / hip.go belong to a different translation unit and are not visible here).
#ifdef __HIP_PLATFORM_AMD__
static void* k_malloc(size_t bytes)            { void* p=NULL; hipMalloc(&p,bytes); return p; }
static void  k_free(void* p)                   { hipFree(p); }
static int   k_h2d(void* d,const void* s,size_t b){ return (int)hipMemcpy(d,s,b,hipMemcpyHostToDevice); }
static int   k_d2h(void* d,const void* s,size_t b){ return (int)hipMemcpy(d,s,b,hipMemcpyDeviceToHost); }
#else
static void* k_malloc(size_t bytes)            { void* p=NULL; cudaMalloc(&p,bytes); return p; }
static void  k_free(void* p)                   { cudaFree(p); }
static int   k_h2d(void* d,const void* s,size_t b){ return (int)cudaMemcpy(d,s,b,cudaMemcpyHostToDevice); }
static int   k_d2h(void* d,const void* s,size_t b){ return (int)cudaMemcpy(d,s,b,cudaMemcpyDeviceToHost); }
#endif
*/
import "C"

import (
	"fmt"
	"strconv"
	"unsafe"
)

// Launch runs a program's kernel launcher on the device-owning thread and checks the
// status it returns (DeviceAccess).
func (b *gpuBackend) Launch(name string, f func() int) {
	b.do(func() { ckLaunch(C.int(f()), name) })
}

// UploadInts uploads an int32 array; freed via FreeDev.
func (b *gpuBackend) UploadInts(x []int32) unsafe.Pointer {
	var p unsafe.Pointer
	b.do(func() {
		p = ckDevAlloc(C.k_malloc(C.size_t(len(x)*4)), len(x)*4, "UploadInts")
		ckDev(C.k_h2d(p, unsafe.Pointer(&x[0]), C.size_t(len(x)*4)), "memcpy H2D (ints)")
	})
	return p
}

// UploadFloats uploads a flat float64 array; freed via FreeDev.
func (b *gpuBackend) UploadFloats(x []float64) unsafe.Pointer {
	var p unsafe.Pointer
	b.do(func() {
		p = ckDevAlloc(C.k_malloc(C.size_t(len(x)*elemSize)), len(x)*elemSize, "UploadFloats")
		ckDev(C.k_h2d(p, unsafe.Pointer(&x[0]), C.size_t(len(x)*elemSize)), "memcpy H2D (floats)")
	})
	return p
}

// FreeDev frees an UploadInts or UploadFloats buffer.
func (b *gpuBackend) FreeDev(p unsafe.Pointer) { b.do(func() { C.k_free(p) }) }

// DevPtr is the device pointer backing a resident vector.
func (b *gpuBackend) DevPtr(v Vector) unsafe.Pointer { return v.(devVec).ptr() }

// Scratch returns the backend's reusable device buffer, grown to hold n float64
// (DeviceAccess). It follows the precedent of the batched-GEMM pointer arrays
// (ensurePtrCap): what fills it runs once per apply, so a device malloc/free pair per
// call would put allocator churn on the hot path.
func (b *gpuBackend) Scratch(n int) unsafe.Pointer {
	b.do(func() {
		if b.scratchCap < n {
			if b.scratchBuf != nil {
				devFree(b.scratchBuf)
			}
			b.scratchBuf = devMalloc(n)
			b.scratchCap = n
		}
	})
	return b.scratchBuf
}

// WrapMat is a DeviceMat over device memory the caller filled (DeviceAccess).
func (b *gpuBackend) WrapMat(p unsafe.Pointer, rows, cols int) DeviceMat {
	return devMat{p: p, rows: rows, cols: cols}
}

// DownloadMat copies a resident block back to the host (row-major). Verification only.
func (b *gpuBackend) DownloadMat(m DeviceMat) []float64 {
	dm := m.(devMat)
	out := make([]float64, dm.rows*dm.cols)
	if len(out) == 0 {
		return out
	}
	b.do(func() { devD2H(out, dm.p) })
	return out
}

// ---- backend.TensorKernels (tensor.go; kernels in tensor_kernels.cu) ----

// devTensorMap is a resident signed index map.
type devTensorMap struct {
	elem, row, sign unsafe.Pointer
	n               int
}

func (m *devTensorMap) Len() int { return m.n }

// TensorEinsum launches the label kernel: one thread per assignment of the labels out
// carries, the others summed in the thread.
func (b *gpuBackend) TensorEinsum(alpha float64, out, a TensorOperand, bo *TensorOperand) error {
	ops := []TensorOperand{out, a}
	if bo != nil {
		ops = append(ops, *bo)
	}
	p, err := PlanTensor(ops...)
	if err != nil {
		return err
	}
	var outerDim, innerDim, oO, oA, oB, iA, iB []C.longlong
	for _, l := range p.LoopOrder() {
		sb := 0
		if bo != nil {
			sb = p.Strides[2][l]
		}
		if p.Strides[0][l] != 0 {
			outerDim = append(outerDim, C.longlong(p.Dims[l]))
			oO = append(oO, C.longlong(p.Strides[0][l]))
			oA = append(oA, C.longlong(p.Strides[1][l]))
			oB = append(oB, C.longlong(sb))
		} else {
			innerDim = append(innerDim, C.longlong(p.Dims[l]))
			iA = append(iA, C.longlong(p.Strides[1][l]))
			iB = append(iB, C.longlong(sb))
		}
	}
	first := func(x []C.longlong) *C.longlong {
		if len(x) == 0 {
			return nil
		}
		return &x[0]
	}
	hasB := C.int(0)
	var bp unsafe.Pointer
	if bo != nil {
		hasB = 1
		bp = bo.V.(devVec).ptr()
	}
	b.do(func() {
		ckLaunch(C.tensor_einsum_launch(C.int(len(outerDim)), C.int(len(innerDim)), hasB,
			first(outerDim), first(innerDim), first(oO), first(oA), first(oB), first(iA), first(iB),
			C.double(alpha), (*C.double)(out.V.(devVec).ptr()), (*C.double)(a.V.(devVec).ptr()),
			(*C.double)(bp)), "tensor_einsum")
	})
	return nil
}

// UploadTensorMap makes a signed index map resident.
func (b *gpuBackend) UploadTensorMap(elem []int64, row []int32, sign []int8) TensorMap {
	m := &devTensorMap{n: len(elem)}
	if m.n == 0 {
		return m
	}
	up := func(src unsafe.Pointer, bytes int, what string) unsafe.Pointer {
		p := ckDevAlloc(C.k_malloc(C.size_t(bytes)), bytes, what)
		ckDev(C.k_h2d(p, src, C.size_t(bytes)), "memcpy H2D ("+what+")")
		return p
	}
	b.do(func() {
		m.elem = up(unsafe.Pointer(&elem[0]), 8*m.n, "tensor map elem")
		m.row = up(unsafe.Pointer(&row[0]), 4*m.n, "tensor map row")
		m.sign = up(unsafe.Pointer(&sign[0]), m.n, "tensor map sign")
	})
	return m
}

// FreeTensorMap releases an UploadTensorMap allocation.
func (b *gpuBackend) FreeTensorMap(tm TensorMap) {
	m := tm.(*devTensorMap)
	if m.n == 0 {
		return
	}
	b.do(func() {
		devFree(m.elem)
		devFree(m.row)
		devFree(m.sign)
	})
	m.n = 0
}

// TensorUnpack scatters a packed panel into a spin-block tensor.
func (b *gpuBackend) TensorUnpack(t Vector, tsize int, y Vector, ld, cols int, tm TensorMap) {
	m := tm.(*devTensorMap)
	if m.n == 0 || cols == 0 {
		return
	}
	b.do(func() {
		ckLaunch(C.tensor_unpack_launch(C.longlong(m.n), C.int(cols), C.longlong(tsize), C.longlong(ld),
			(*C.longlong)(m.elem), (*C.int)(m.row), (*C.schar)(m.sign),
			(*C.double)(y.(devVec).ptr()), (*C.double)(t.(devVec).ptr())), "tensor_unpack")
	})
}

// TensorPack gathers a spin-block tensor back into a packed panel (accumulating).
func (b *gpuBackend) TensorPack(out Vector, ld, cols int, t Vector, tsize int, tm TensorMap) {
	m := tm.(*devTensorMap)
	if m.n == 0 || cols == 0 {
		return
	}
	b.do(func() {
		ckLaunch(C.tensor_pack_launch(C.longlong(m.n), C.int(cols), C.longlong(tsize), C.longlong(ld),
			(*C.longlong)(m.elem), (*C.int)(m.row), (*C.schar)(m.sign),
			(*C.double)(t.(devVec).ptr()), (*C.double)(out.(devVec).ptr())), "tensor_pack")
	})
}

// GemmStridedBatched runs nb same-shaped products at fixed strides in one cuBLAS call.
func (b *gpuBackend) GemmStridedBatched(transA, transB bool, m, n, k, nb int, a Vector, lda int,
	bv Vector, ldb int, c Vector) {
	if nb == 0 || m == 0 || n == 0 {
		return
	}
	b.do(func() {
		blasGemmStridedBatched(b.h, transA, transB, m, n, k, 1,
			a.(devVec).ptr(), lda, m*k, bv.(devVec).ptr(), ldb, k*n, 0, c.(devVec).ptr(), m, m*n, nb)
	})
}

// ---------------------------------------------------------------------------
// BandEigKernels: the projected banded eigensolver's eigenvector replay
// ---------------------------------------------------------------------------

// bandEigDeviceThreads is the kernel block size for the eigenvector replay, settable with
// GOHPC_EIG_THREADS so the value can be measured rather than guessed.
//
// It matters more than a block size usually does: the replay's only parallelism is the accumulated
// row count (~3080 in production), so a large block size leaves most of the GPU idle — 256 threads
// is 12 blocks on 132 SMs. 0 keeps the kernel's own default. See the note in bandeig_kernels.cu and
// BenchmarkGPUBandEigReplay, which sweeps it.
var bandEigDeviceThreads = envInt("EIG_THREADS", 0)

func envInt(name string, def int) int {
	if v := env(name); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			return n
		}
	}
	return def
}

// devBandEigZ is a device-resident eigenvector accumulator plus the staging buffers for one
// recorded batch. The tape buffers are allocated once at the batch size the caller first presents
// and then reused: a production reduction flushes ~2e6 times, so a malloc/free pair per flush
// would be pure allocator churn on the hot path — the same reasoning as Scratch.
type devBandEigZ struct {
	be          *gpuBackend
	z           unsafe.Pointer
	kind, col   unsafe.Pointer
	f1, f2      unsafe.Pointer
	rows, ld, n int
	capOps      int // ops the tape buffers hold
}

// NewBandEigZ uploads the already-seeded accumulator and sizes the tape staging buffers lazily.
func (b *gpuBackend) NewBandEigZ(z []float64, rows, ld, n int) BandEigZ {
	if rows <= 0 || ld < rows || n <= 0 || len(z) < ld*n {
		panic(fmt.Sprintf("backend: NewBandEigZ rows=%d ld=%d n=%d len(z)=%d", rows, ld, n, len(z)))
	}
	a := &devBandEigZ{be: b, rows: rows, ld: ld, n: n}
	nbytes := len(z) * elemSize
	b.do(func() {
		a.z = ckDevAlloc(C.k_malloc(C.size_t(nbytes)), nbytes, "NewBandEigZ (z)")
		ckDev(C.k_h2d(a.z, unsafe.Pointer(&z[0]), C.size_t(nbytes)), "memcpy H2D (bandeig z)")
	})
	return a
}

// ensureTape grows the staging buffers to hold nops ops.
func (a *devBandEigZ) ensureTape(nops int) {
	if nops <= a.capOps {
		return
	}
	a.freeTape()
	a.be.do(func() {
		a.kind = ckDevAlloc(C.k_malloc(C.size_t(nops)), nops, "bandeig tape (kind)")
		a.col = ckDevAlloc(C.k_malloc(C.size_t(nops*4)), nops*4, "bandeig tape (col)")
		a.f1 = ckDevAlloc(C.k_malloc(C.size_t(nops*elemSize)), nops*elemSize, "bandeig tape (f1)")
		a.f2 = ckDevAlloc(C.k_malloc(C.size_t(nops*elemSize)), nops*elemSize, "bandeig tape (f2)")
	})
	a.capOps = nops
}

func (a *devBandEigZ) freeTape() {
	if a.capOps == 0 {
		return
	}
	a.be.do(func() {
		C.k_free(a.kind)
		C.k_free(a.col)
		C.k_free(a.f1)
		C.k_free(a.f2)
	})
	a.kind, a.col, a.f1, a.f2, a.capOps = nil, nil, nil, nil, 0
}

// Replay uploads one recorded batch and applies it, one thread per accumulated row.
func (a *devBandEigZ) Replay(kind []uint8, col []int32, f1, f2 []float64, nops int,
	seg []int32, segPar []bool) {
	if nops <= 0 {
		return
	}
	if len(kind) < nops || len(col) < nops || len(f1) < nops || len(f2) < nops {
		panic(fmt.Sprintf("backend: BandEigZ.Replay nops=%d exceeds tape lengths %d/%d/%d/%d",
			nops, len(kind), len(col), len(f1), len(f2)))
	}
	a.ensureTape(nops)
	a.be.do(func() {
		ckDev(C.k_h2d(a.kind, unsafe.Pointer(&kind[0]), C.size_t(nops)), "memcpy H2D (bandeig kind)")
		ckDev(C.k_h2d(a.col, unsafe.Pointer(&col[0]), C.size_t(nops*4)), "memcpy H2D (bandeig col)")
		ckDev(C.k_h2d(a.f1, unsafe.Pointer(&f1[0]), C.size_t(nops*elemSize)), "memcpy H2D (bandeig f1)")
		ckDev(C.k_h2d(a.f2, unsafe.Pointer(&f2[0]), C.size_t(nops*elemSize)), "memcpy H2D (bandeig f2)")
		// One launch per run, on the default stream: stream semantics order them, so consecutive runs
		// need no barrier, and the cost is async launch throughput rather than latency. A concurrent
		// run gets a 2-D grid over (rows x ops) — the parallelism the one-op-at-a-time kernel lacked.
		lo := 0
		// Branch rather than take a function value: a cgo function is not a Go func value.
		emit := func(hi int, par bool) {
			if hi <= lo {
				return
			}
			if par && hi-lo > 1 {
				ckLaunch(C.bandeig_replay_z_par(C.int(a.rows), C.int(a.ld), C.int(lo), C.int(hi),
					C.int(bandEigDeviceThreads), (*C.uchar)(a.kind), (*C.int)(a.col),
					(*C.double)(a.f1), (*C.double)(a.f2), (*C.double)(a.z)), "bandeig_replay_z_par")
			} else {
				ckLaunch(C.bandeig_replay_z_launch(C.int(a.rows), C.int(a.ld), C.int(lo), C.int(hi),
					C.int(bandEigDeviceThreads), (*C.uchar)(a.kind), (*C.int)(a.col),
					(*C.double)(a.f1), (*C.double)(a.f2), (*C.double)(a.z)), "bandeig_replay_z")
			}
			lo = hi
		}
		for i, b := range seg {
			par := false
			if i < len(segPar) {
				par = segPar[i]
			}
			emit(int(b), par)
		}
		emit(nops, false)
	})
}

// SwapCols exchanges two columns (1-based), for the eigenvalue sort.
func (a *devBandEigZ) SwapCols(i, k int) {
	if i == k {
		return
	}
	a.be.do(func() {
		ckLaunch(C.bandeig_swap_z_launch(C.int(a.rows), C.int(a.ld), C.int(i), C.int(k),
			(*C.double)(a.z)), "bandeig_swap_z")
	})
}

// Download copies the accumulator back to the host.
func (a *devBandEigZ) Download(z []float64) {
	if len(z) < a.ld*a.n {
		panic(fmt.Sprintf("backend: BandEigZ.Download needs %d elements, got %d", a.ld*a.n, len(z)))
	}
	a.be.do(func() {
		ckDev(C.k_d2h(unsafe.Pointer(&z[0]), a.z, C.size_t(a.ld*a.n*elemSize)),
			"memcpy D2H (bandeig z)")
	})
}

// Free releases the accumulator and the tape staging buffers.
func (a *devBandEigZ) Free() {
	a.freeTape()
	if a.z != nil {
		a.be.do(func() { C.k_free(a.z) })
		a.z = nil
	}
}
