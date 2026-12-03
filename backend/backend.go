// Package backend is a real, double-precision linear-algebra layer for programs that
// keep their large arrays resident on whatever does the arithmetic: a solver or a
// propagator is written once against Backend, on opaque Vector handles, and runs on
// the host (Gonum, optionally OpenBLAS), on one GPU (cuBLAS or hipBLAS), or
// row-partitioned over several (the distributed backend).
//
// The contract, which the programs built on it rely on:
//
//   - float64 only. Complex arithmetic is the caller's, as pairs of real vectors; the
//     interface has no complex entry point and is not to grow one.
//   - Accumulating updates. GEMV, GEMM and AXPY add into their output (beta = 1 unless
//     the call says otherwise), which is the shape of sigma = M x.
//   - New kernels are optional capabilities. A backend advertises one by implementing
//     a small interface (BatchedGemm, DiagPanel, TensorKernels, BandEigKernels, ...)
//     that callers detect with a type assertion, and every capability has a working
//     fallback on a backend without it. Backend itself does not grow.
//   - A program's own device kernels stay in the program. DeviceAccess is the seam:
//     it runs a launcher on the thread that owns a device and hands out the device
//     pointers behind resident vectors.
//
// The package began as the compute layer of ADCgo (algebraic diagrammatic
// construction, a real-symmetric eigenproblem -- hence real throughout) and is also
// what MCTDHgo's wavefunction propagation runs on; comments that speak of Lanczos
// blocks, satellites or mat-vecs are from there.
package backend

import (
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"
	"unsafe"

	"gonum.org/v1/gonum/blas"
	"gonum.org/v1/gonum/blas/blas64"
	"gonum.org/v1/gonum/mat"
)

// Vec is a dense real host vector with unit stride. It is the host-side data
// interchange type (upload/download, small analysis GEMVs); the solver hotpath
// works on opaque Vector handles instead.
type Vec = []float64

// Vector is an opaque handle to a backend-resident vector. Host backends wrap a
// []float64; device backends wrap a device pointer. Slice returns a view sharing
// the same storage, so a GEMV can write into a sub-range of a resident output
// vector without copying (the block offsets of the DIP mat-vec).
type Vector interface {
	Len() int
	Slice(off, n int) Vector
}

// DeviceMat is an opaque handle to a backend-resident dense matrix, uploaded once
// (the immutable integral/operator blocks) and reused on every apply.
type DeviceMat interface {
	Dims() (rows, cols int)
}

// BlockView is a mutable, column-major view onto a backend-resident Vector: column
// j occupies [j*Ld, j*Ld+Rows). It is the level-3 counterpart of Vector — a panel
// of vectors that GEMM can consume in one call.
//
// Column-major is load-bearing. It makes each column contiguous, so a column is a
// plain V.Slice(j*Ld, Rows) usable anywhere a Vector is (in particular as the
// argument to a mat-vec), and it is cuBLAS's native layout, so the GPU shim passes
// it straight through. Contrast Mat, which is row-major and immutable and stays the
// host-side assembly type for the operator blocks.
type BlockView struct {
	V          Vector // backing storage; at least Ld*(Cols-1)+Rows long
	Rows, Cols int
	Ld         int // leading dimension, >= Rows
}

// Col returns column j as a Vector sharing storage.
func (b BlockView) Col(j int) Vector { return b.V.Slice(j*b.Ld, b.Rows) }

// Cut returns the leading n columns of b, sharing storage.
func (b BlockView) Cut(n int) BlockView { b.Cols = n; return b }

// ColRange returns columns [lo, hi) of b, sharing storage.
func (b BlockView) ColRange(lo, hi int) BlockView {
	if hi == lo {
		// An empty range has no last column to measure the view by: the length below would
		// be Rows-Ld, which is negative whenever the panel is a row band of a wider one.
		return BlockView{V: b.V.Slice(0, 0), Rows: b.Rows, Cols: 0, Ld: b.Ld}
	}
	return BlockView{V: b.V.Slice(lo*b.Ld, (hi-lo-1)*b.Ld+b.Rows), Rows: b.Rows, Cols: hi - lo, Ld: b.Ld}
}

// RowRange returns rows [r0, r0+rows) of every column, sharing storage. Column j of
// the result begins at offset j*Ld of the sliced buffer, so the leading dimension is
// unchanged — this is how an operator block addresses its row band of a panel.
func (b BlockView) RowRange(r0, rows int) BlockView {
	if b.Cols == 0 {
		return BlockView{V: b.V.Slice(0, 0), Rows: rows, Cols: 0, Ld: b.Ld}
	}
	return BlockView{V: b.V.Slice(r0, (b.Cols-1)*b.Ld+rows), Rows: rows, Cols: b.Cols, Ld: b.Ld}
}

// general reinterprets the column-major block as the row-major blas64.General of its
// transpose: identical memory, dims swapped, Stride = Ld. Callers compensate by
// swapping the operand order and transpose flags (see Gonum.Gemm).
func (b BlockView) general(data []float64) blas64.General {
	// BLAS checks the leading dimension before its empty-operand quick return, so a panel
	// with no rows (Ld = 0) must still present a stride of at least one.
	return blas64.General{Rows: b.Cols, Cols: b.Rows, Stride: max(1, b.Ld), Data: data}
}

// Mat is a dense real matrix stored row-major (Data[i*Cols+j]), matching the
// gonum blas64.General convention. It is the host-side assembly type for the
// operator blocks and the dense validation path; UploadMat turns one into a
// backend-resident DeviceMat. Column-major mapping for cuBLAS/hipBLAS is handled
// inside those backends; it does not leak into the solver.
type Mat struct {
	Rows, Cols int
	Data       []float64
}

// NewMat allocates an r×c zero matrix.
func NewMat(r, c int) Mat { return Mat{Rows: r, Cols: c, Data: make([]float64, r*c)} }

// At returns element (i,j).
func (m Mat) At(i, j int) float64 { return m.Data[i*m.Cols+j] }

// Set assigns element (i,j).
func (m Mat) Set(i, j int, v float64) { m.Data[i*m.Cols+j] = v }

func (m Mat) general() blas64.General {
	return blas64.General{Rows: m.Rows, Cols: m.Cols, Stride: max(1, m.Cols), Data: m.Data}
}

// MulVec returns m·x as a fresh host vector (no accumulation). Used by the small,
// host-resident analysis GEMVs (population U/O transforms), which are off the
// Lanczos hotpath and need no device backend.
func (m Mat) MulVec(x Vec) Vec {
	y := make([]float64, m.Rows)
	blas64.Gemv(blas.NoTrans, 1, m.general(), vector(x), 0, vector(y))
	return y
}

// MatMul returns a·b for row-major host matrices. Used for the Ritz back-transform
// (main × dim times dim × dim), which is off the device — the main-space slice of the
// basis is tiny next to the basis itself, so bringing it home beats uploading the
// dim×dim eigenvector matrix. Threaded when built with the openblas tag.
func MatMul(a, b Mat) Mat {
	if a.Cols != b.Rows {
		panic("backend: MatMul shape mismatch")
	}
	c := NewMat(a.Rows, b.Cols)
	blas64.Gemm(blas.NoTrans, blas.NoTrans, 1, a.general(), b.general(), 0, c.general())
	return c
}

// Transpose returns mᵀ as a fresh host matrix. MatMul takes no transpose flags — the
// solver never needs them — so the one-electron AO→MO transforms (Cᵀ·A·C) form the
// transpose explicitly. The matrices involved are nAO-sized, not sector-sized.
func Transpose(m Mat) Mat {
	t := NewMat(m.Cols, m.Rows)
	for i := range m.Rows {
		for j := range m.Cols {
			t.Set(j, i, m.At(i, j))
		}
	}
	return t
}

// AddSubMat accumulates alpha*src into the sub-block of m whose top-left corner
// is (r0,c0): m[r0+i, c0+j] += alpha*src[i,j]. Mirrors a BLAS daxpy of an
// integral block into a matrix sub-region.
func (m Mat) AddSubMat(r0, c0 int, alpha float64, src Mat) {
	for i := range src.Rows {
		base := (r0+i)*m.Cols + c0
		srow := i * src.Cols
		for j := range src.Cols {
			m.Data[base+j] += alpha * src.Data[srow+j]
		}
	}
}

// AddSubVec accumulates alpha*v as a column at rows [r0, r0+len(v)) in column c0:
// m[r0+i, c0] += alpha*v[i].
func (m Mat) AddSubVec(r0, c0 int, alpha float64, v []float64) {
	for i, x := range v {
		m.Data[(r0+i)*m.Cols+c0] += alpha * x
	}
}

// AddSubDiagConst adds alpha to the first n diagonal elements of the sub-block
// anchored at (r0,c0): m[r0+d, c0+d] += alpha for d in [0,n). The caller passes
// the sub-block's diagonal length explicitly — inferring it from the matrix edge
// (min(Rows-r0, Cols-c0)) is wrong for a sub-block that is not flush with the
// bottom-right corner, e.g. the top-left spin part of a spin-doubled block,
// where it would spill the constant onto the other spin parts' diagonals.
func (m Mat) AddSubDiagConst(r0, c0, n int, alpha float64) {
	for d := range n {
		m.Data[(r0+d)*m.Cols+(c0+d)] += alpha
	}
}

// AddSubDiagVec adds v[d] to the diagonal of the sub-block anchored at (r0,c0).
func (m Mat) AddSubDiagVec(r0, c0 int, v []float64) {
	for d, x := range v {
		m.Data[(r0+d)*m.Cols+(c0+d)] += x
	}
}

// Backend is the set of real linear-algebra kernels the solver may use. Vectors
// and matrices are backend-resident handles (Vector, DeviceMat); Upload/Download
// move data across the host boundary, which host backends make ~free.
type Backend interface {
	// Memory management for resident vectors.
	Alloc(n int) Vector        // resident zero vector of length n
	Upload(host Vec) Vector    // resident copy of a host vector
	Download(v Vector) Vec     // host copy of a resident vector
	Zero(v Vector)             // v[:] = 0
	Copy(dst, src Vector)      // dst[:] = src
	Free(v Vector)             // release (no-op for host backends)
	UploadMat(m Mat) DeviceMat // resident form of an (immutable) block; a host backend keeps m itself
	FreeMat(m DeviceMat)       // release an UploadMat allocation (no-op for host backends)

	// BLAS-1 on resident vectors (scalars are returned to the host).
	Axpy(alpha float64, x, y Vector) // y += alpha*x
	Dot(x, y Vector) float64         // xᵀy
	Nrm2(x Vector) float64           // ‖x‖₂
	Scal(alpha float64, x Vector)    // x *= alpha

	// AxpyDiag applies a resident diagonal operator block: y += d ⊙ x (elementwise
	// product accumulate), with d, x, y equal-length views. It lets a purely diagonal
	// block — e.g. the CVS-ADC(4) 3h2p/3h2p block, whose off-diagonal WERT3 coupling is
	// deferred — be stored and applied as an O(n) vector instead of a dense n×n matrix,
	// which is the difference between a few MB and terabytes for a large satellite space.
	AxpyDiag(d, x, y Vector)

	// BLAS-2 on resident vectors: y += alpha*a*x (GemvN) or y += alpha*aᵀ*x
	// (GemvT). x and y are typically Slice views onto the block offsets.
	GemvN(alpha float64, a DeviceMat, x, y Vector)
	GemvT(alpha float64, a DeviceMat, x, y Vector)

	// BLAS-3 on resident column-major panels: c := alpha*op(a)*op(b) + beta*c,
	// where op(x) is xᵀ when the corresponding trans flag is set. This is what
	// keeps the block-Lanczos reorthogonalization and the projected-matrix build
	// off the BLAS-1 path, where per-call overhead (host sync on a GPU, no
	// threading on a CPU) dominates the O(n) arithmetic.
	Gemm(transA, transB bool, alpha float64, a, b BlockView, beta float64, c BlockView)

	// GemmMat is the level-3 counterpart of GemvN/GemvT: c := alpha*op(a)*b + beta*c
	// for a resident, row-major, immutable operator block a (as returned by
	// UploadMat) against a column-major panel b. It lets the mat-vec apply the whole
	// operator to a block of vectors at once, streaming each block once per block
	// rather than once per vector.
	GemmMat(transA bool, alpha float64, a DeviceMat, b BlockView, beta float64, c BlockView)

	// GemmMatBatched applies GemmMat to a whole batch in one call. Every a[i] must have
	// the same dimensions, every b[i] the same Rows/Cols/Ld, every c[i] the same
	// Rows/Cols/Ld — and the c[i] must be pairwise non-overlapping, because a batched
	// GEMM runs its members concurrently and they accumulate (beta = 1).
	// PlanBatches builds batches satisfying exactly that contract. On a GPU this is one
	// kernel launch instead of len(a); on a host backend the members are shared out
	// over GOMAXPROCS workers.
	GemmMatBatched(transA bool, alpha float64, a []DeviceMat, b []BlockView, beta float64, c []BlockView)

	// SymEig returns the ascending eigenvalues and eigenvectors (as columns of
	// the returned Mat) of the symmetric host matrix a. The upper triangle of a is
	// read. Used for the dense validation path and to diagonalize the (small)
	// projected matrix inside Lanczos — always small, hence host-side.
	SymEig(a Mat) (evals []float64, evecs Mat)
}

// BufferedDownloader is an optional capability: copy a resident vector into a caller-owned host
// slice instead of returning a freshly allocated one.
//
// It exists for the checkpoint writer, which streams the Krylov basis off the backend in
// fixed-width column chunks. With plain Download every chunk is a fresh multi-hundred-MB slice, so
// the bytes allocated per checkpoint scale with the basis width and the run's total allocation
// scales with dim² — ~1 TB for a long production SIP solve. Go returns large freed spans to the OS
// only lazily, so that churn accumulates as RSS until the cgroup OOM-kills the job (the 733 GB
// kill, jobs 14040959 / 14075367). Reusing one buffer removes the churn at its source rather than
// relying on the scavenger keeping up.
//
// Backends that do not implement it keep working via Download; the difference is allocation
// behaviour, never results.
type BufferedDownloader interface {
	// DownloadInto copies v's elements into dst, which must have len(dst) >= v.Len().
	DownloadInto(dst Vec, v Vector)
}

// StridedDownloader is an optional capability: copy a strided sub-block of a resident panel
// to the host in ONE transfer.
//
// It exists for the Ritz back-transform, which needs only the leading `main` rows of every
// basis column. Those rows are `cols` short runs `ld` apart — a rectangle, not a contiguous
// span — so without this the only options were one Download per column (a blocking round-trip
// each, and `dim` runs into the thousands) or downloading the whole n×dim basis, which is the
// hundreds of GB the low-memory solver exists to avoid.
//
// Backends that do not implement it simply keep the per-column loop; there is no correctness
// difference, so this is a capability rather than a Backend method.
type StridedDownloader interface {
	// Download2D returns a compact rows×cols column-major host copy of the sub-block whose
	// first column begins at v's start and whose columns are ld elements apart. Requires
	// rows <= ld and (cols-1)*ld+rows within v.
	Download2D(v Vector, rows, cols, ld int) Vec
}

// HostData is an optional capability implemented by host-resident backends (Gonum):
// it exposes the raw backing slice of a resident Vector so a matrix-free operator
// block can read/write panel data in place, without Download/Upload copies. Device
// backends deliberately do not implement it (their vectors have no host copy) — a
// matrix-free block selects a device-kernel path instead (see ADCgo, internal/adc/sip
// matfree.go).
type HostData interface {
	HostSlice(v Vector) []float64
}

// PanelScatterAdd is the optional capability a row-partitioned backend (the distributed
// multi-device backend) implements so a matrix-free operator can add a full host output panel
// back into a partitioned resident panel — each device receives its own row band. Together
// with Download (which gathers the full input panel to host), it lets the DIP satellite region
// run matrix-free under -mgpu: the dense main/coupling blocks and the Krylov panels stay
// partitioned across the devices, and the satellite region — the multi-TB memory hog — is
// recomputed instead of materialized (dip/matfree_dist.go). Host and single-device backends do
// not implement it (they take the HostData / DeviceAccess paths directly).
type PanelScatterAdd interface {
	// AddPanel adds the full n×cols column-major host panel into dst (dst += full), scattering
	// each device its row band. cols is inferred from len(full) and the backend's row count.
	AddPanel(dst Vector, full []float64)
}

// PartitionedDevices is the capability a row-partitioned multi-device backend exposes so an
// operator block can run a PER-DEVICE apply: each device recomputes only its own output row
// band on-device, instead of the whole block being gathered to the host, contracted on CPU and
// scattered back (the PanelScatterAdd path). It is what dip/matfree_dist.go needs and what
// PanelScatterAdd — a single AddPanel — cannot provide: the sub-backends, their partition
// boundaries and their peer capability are all unexported state of the distributed backend.
//
// Implemented by the distributed backend only. A single-device or host backend does not
// implement it, so those keep taking the DeviceAccess / HostData paths directly.
type PartitionedDevices interface {
	// NumParts is the number of row partitions (one per device).
	NumParts() int

	// Bounds returns a copy of the NumParts()+1 ascending global row boundaries: device d owns
	// rows [Bounds()[d], Bounds()[d+1]). Callers MUST derive any row band from this slice
	// rather than recomputing a partitioning of their own, so a band can never drift from the
	// one the panels were actually allocated against.
	Bounds() []int

	// PartBackend returns the sub-backend owning partition d.
	PartBackend(d int) Backend

	// PartDevice returns partition d's device handle; ok is false when that
	// sub-backend has none (e.g. a Gonum sub-backend in a host-side correctness test).
	PartDevice(d int) (dev DeviceAccess, ok bool)

	// PartVector returns partition d's local storage for the row-partitioned panel v. Its
	// leading dimension is Bounds()[d+1]-Bounds()[d].
	//
	// Resolve this FRESH on every apply. The Mode-B ring buffer hands the operator a column
	// range whose offset ping-pongs between iterations (lanczos/lowmem.go), and a device
	// pointer is only materialized when queried — caching one across applies reads the wrong
	// half of the ring from the second iteration onward, silently.
	PartVector(v Vector, d int) Vector

	// AllPeered reports whether every ordered pair of distinct sub-backends has peer access,
	// i.e. whether a device-to-device gather can run over NVLink instead of staging through
	// the host. False when any sub-backend is not peer-capable (e.g. Gonum).
	AllPeered() bool
}

// BandEigKernels is the optional capability a device backend advertises when it can replay the
// projected banded eigensolver's deferred eigenvector rotations on the device
// (ADCgo, internal/adc/lanczos, zTape). Detect it with a type assertion, as callers do for
// DeviceAccess; a backend without it leaves the replay on the host, which is the default.
//
// It exists because that replay is the one part of the Mode B eigensolve that suits a GPU: ~10^14
// two-cell updates streaming over a multi-gigabyte accumulator, independent per row, with no
// reduction. The band reduction that drives it stays on the host — it is a sequential chase that
// synchronizes far too often for kernel launches — so this accelerates a half, not the whole.
type BandEigKernels interface {
	// NewBandEigZ allocates a device-resident rows x n column-major accumulator with leading
	// dimension ld, initialized from host z (which the caller has already seeded). The handle owns
	// the device memory until Free.
	NewBandEigZ(z []float64, rows, ld, n int) BandEigZ
}

// BandEigZ is a device-resident eigenvector accumulator. Replay applies one recorded batch;
// SwapCols serves the eigenvalue sort; Download brings the finished accumulator back.
//
// The op encoding is the zOp* numbering in ADCgo's internal/adc/lanczos/bandeig.go, and col is the second
// (higher) column of a rotation, 1-based. Implementations must reproduce the host replay's
// arithmetic bit for bit — see the note on FMA contraction in backend/bandeig_kernels.cu.
type BandEigZ interface {
	// Replay applies kind[:nops] in order.
	//
	// seg partitions [0,nops) into runs by end offset, and segPar says per run whether its ops may be
	// applied CONCURRENTLY — which they may exactly when they touch pairwise-disjoint columns. The
	// band reduction's rotations do (its chase advances by the bandwidth, so consecutive rotations
	// touch disjoint column pairs); the QL sweep's do not (its rotations are chained). An
	// implementation may ignore both and apply everything in order, which is always correct; honouring
	// them is what lets a device use more than `rows`-way parallelism.
	//
	// A nil seg means one sequential run. segPar, when non-nil, is as long as seg.
	Replay(kind []uint8, col []int32, f1, f2 []float64, nops int, seg []int32, segPar []bool)
	// SwapCols exchanges columns i and k (1-based).
	SwapCols(i, k int)
	// Download copies the accumulator into z, which must have room for ld*n.
	Download(z []float64)
	// Free releases the device memory.
	Free()
}

// DeviceAccess is the optional capability through which a program runs device kernels
// of its own: CUDA code that lives in the program's repository, is compiled and linked
// there (by nvcc, or for the hip build by hipcc after HIPIFY), and works on memory this
// package owns. It is the device counterpart of HostData. The cuda and hip backends
// implement it (gpu_kernels.go); Gonum does not, so a caller that finds it absent takes
// its host path.
//
// A kernel launcher is an ordinary cgo call. What it needs from here is to be made on
// the one OS thread that owns the device, with the device's context current -- every
// call into a device is funnelled onto that thread -- and the raw pointers behind the
// handles it is given:
//
//	dev, ok := be.(backend.DeviceAccess)
//	...
//	dev.Launch("my_kernel", func() int {
//		return int(C.my_kernel_launch(C.int(n), (*C.double)(dev.DevPtr(x)), (*C.double)(dev.DevPtr(y))))
//	})
//
// On a row-partitioned backend the handles are per device: PartitionedDevices.PartDevice
// and PartVector.
type DeviceAccess interface {
	// Launch calls f on the device-owning thread and blocks until it returns. f returns
	// a cudaError_t (zero for success); a non-zero status panics on the calling
	// goroutine, naming the kernel. With GOHPC_CUDA_STRICT=1 (or ADCGO_CUDA_STRICT=1)
	// the device is synchronized after every launch, so that an asynchronous fault is
	// reported against the kernel that caused it.
	Launch(name string, f func() int)
	// UploadInts uploads an int32 array to the device; the caller frees it with FreeDev.
	UploadInts(x []int32) unsafe.Pointer
	// UploadFloats uploads a float64 array to the device; freed with FreeDev.
	UploadFloats(x []float64) unsafe.Pointer
	// FreeDev frees an UploadInts or UploadFloats buffer.
	FreeDev(p unsafe.Pointer)
	// DevPtr is the device pointer backing a resident float64 Vector.
	DevPtr(v Vector) unsafe.Pointer
	// Scratch returns a device buffer of at least n float64 that the backend owns and
	// reuses: it is grown on demand and never freed by the caller, so a kernel that
	// materializes something on every apply does not put an allocation on the hot
	// path. A later call may move it; pointers into it are valid until then.
	Scratch(n int) unsafe.Pointer
	// WrapMat is a DeviceMat handle over rows x cols float64 of device memory the caller
	// placed there, row-major -- into Scratch, typically -- for GemmMat and
	// GemmMatBatched to read. The handle owns nothing and is not to be freed.
	WrapMat(p unsafe.Pointer, rows, cols int) DeviceMat
	// DownloadMat copies a resident block back to the host, row-major, len = rows*cols:
	// what lets a kernel's output be compared entry by entry with a host reference.
	// Not for a hot path.
	DownloadMat(m DeviceMat) []float64
}

// hostVec is the Gonum backend's Vector: a plain host slice. Slice shares storage.
type hostVec struct{ d []float64 }

func (v hostVec) Len() int { return len(v.d) }

// Slice is bounded by the view's LENGTH. A plain v.d[off:off+n] is bounded by its capacity,
// which for a column of a panel runs to the end of the panel: a row count one too large
// would then read and accumulate into the next column without a word, on the very backend
// the others are checked against.
func (v hostVec) Slice(off, n int) Vector {
	if off < 0 || n < 0 || off+n > len(v.d) {
		panic(fmt.Sprintf("backend: Slice(%d, %d) outside a vector of length %d", off, n, len(v.d)))
	}
	return hostVec{d: v.d[off : off+n : off+n]}
}

// hostMat is the Gonum backend's DeviceMat: the host Mat itself (blocks are
// immutable, so no copy is needed).
type hostMat struct{ m Mat }

func (h hostMat) Dims() (int, int) { return h.m.Rows, h.m.Cols }

// Gonum is the pure-Go backend, wrapping gonum's blas64 / mat. It is the
// deterministic reference implementation; cross-backend agreement is asserted
// against it. With the `openblas` build tag its BLAS/LAPACK engine is swapped for
// multicore OpenBLAS (see openblas.go); the type and code are otherwise identical.
type Gonum struct{}

func vector(x Vec) blas64.Vector { return blas64.Vector{N: len(x), Inc: 1, Data: x} }

func host(v Vector) []float64 { return v.(hostVec).d }

func (Gonum) Alloc(n int) Vector { return hostVec{d: make([]float64, n)} }

func (Gonum) Upload(h Vec) Vector {
	d := make([]float64, len(h))
	copy(d, h)
	return hostVec{d: d}
}

// Download2D satisfies StridedDownloader (see its doc). On a host backend this is a gather,
// not a transfer, but implementing it keeps the fast path exercised by the gonum-backed tests.
func (Gonum) Download2D(v Vector, rows, cols, ld int) Vec {
	s := host(v)
	out := make([]float64, rows*cols)
	for c := range cols {
		copy(out[c*rows:(c+1)*rows], s[c*ld:c*ld+rows])
	}
	return out
}

// DownloadInto satisfies BufferedDownloader (see its doc): the copy Download would make, into a
// caller-owned buffer.
func (Gonum) DownloadInto(dst Vec, v Vector) {
	s := host(v)
	if len(dst) < len(s) {
		panic(fmt.Sprintf("backend: DownloadInto dst too small (%d < %d)", len(dst), len(s)))
	}
	copy(dst[:len(s)], s)
}

func (Gonum) Download(v Vector) Vec {
	s := host(v)
	out := make([]float64, len(s))
	copy(out, s)
	return out
}

func (Gonum) Zero(v Vector) {
	d := host(v)
	for i := range d {
		d[i] = 0
	}
}

func (Gonum) Copy(dst, src Vector) { copy(host(dst), host(src)) }
func (Gonum) Free(Vector)          {}

func (Gonum) UploadMat(m Mat) DeviceMat { return hostMat{m: m} }
func (Gonum) FreeMat(DeviceMat)         {}

// HostSlice exposes the resident vector's backing slice (Gonum vectors are host
// slices, so this is zero-copy). Lets a matrix-free operator block read/write panels
// in place. See backend.HostData.
func (Gonum) HostSlice(v Vector) []float64 { return host(v) }

// Gemm computes c := alpha*op(a)*op(b) + beta*c on column-major panels.
//
// gonum's blas64 is row-major, and the row-major reading of a column-major panel is
// its transpose. Transposing the identity C = op(A)·op(B) gives
// Cᵀ = op(B)ᵀ·op(A)ᵀ, and op(X)ᵀ is exactly the row-major view of X carrying the
// same trans flag. So the row-major call is the operands swapped, flags following
// their operands — no flag inversion.
func (Gonum) Gemm(transA, transB bool, alpha float64, a, b BlockView, beta float64, c BlockView) {
	t := func(v bool) blas.Transpose {
		if v {
			return blas.Trans
		}
		return blas.NoTrans
	}
	k := a.Cols
	if transA {
		k = a.Rows
	}
	if k == 0 || c.Rows == 0 || c.Cols == 0 {
		scaleHostPanel(c, beta)
		return
	}
	blas64.Gemm(t(transB), t(transA), alpha,
		b.general(host(b.V)), a.general(host(a.V)), beta, c.general(host(c.V)))
}

// scaleHostPanel is what a product with nothing to sum leaves of c := alpha*a*b + beta*c.
// BLAS validates the storage of its operands before it looks for an empty one, and an
// empty panel has no storage to validate, so the host takes this case itself.
func scaleHostPanel(c BlockView, beta float64) {
	if beta == 1 || c.Rows == 0 {
		return
	}
	d := host(c.V)
	for j := range c.Cols {
		col := d[j*c.Ld : j*c.Ld+c.Rows]
		for i := range col {
			col[i] *= beta
		}
	}
}

func (Gonum) AxpyDiag(d, x, y Vector) {
	dd, xd, yd := host(d), host(x), host(y)
	for i, dv := range dd {
		yd[i] += dv * xd[i]
	}
}

func (Gonum) Axpy(alpha float64, x, y Vector) { blas64.Axpy(alpha, vector(host(x)), vector(host(y))) }
func (Gonum) Dot(x, y Vector) float64         { return blas64.Dot(vector(host(x)), vector(host(y))) }
func (Gonum) Nrm2(x Vector) float64           { return blas64.Nrm2(vector(host(x))) }
func (Gonum) Scal(alpha float64, x Vector)    { blas64.Scal(alpha, vector(host(x))) }

// GemmMat computes c := alpha*op(a)*b + beta*c with a row-major (a) and column-major
// (b, c). Transposing, Cᵀ = Bᵀ·op(A)ᵀ: rmB and rmC are the row-major readings of the
// column-major panels, and op(A)ᵀ is the row-major general of a carrying the negated
// trans flag.
func (Gonum) GemmMat(transA bool, alpha float64, a DeviceMat, b BlockView, beta float64, c BlockView) {
	ta := blas.Trans // op(A)ᵀ = Aᵀ when transA is false
	if transA {
		ta = blas.NoTrans
	}
	if m := a.(hostMat).m; m.Rows == 0 || m.Cols == 0 || c.Cols == 0 {
		scaleHostPanel(c, beta)
		return
	}
	blas64.Gemm(blas.NoTrans, ta, alpha,
		b.general(host(b.V)), a.(hostMat).m.general(), beta, c.general(host(c.V)))
}

// GemmMatBatched shares the members of a batch out over the host's cores.
//
// A block-sparse operator is thousands of small blocks, and a BLAS call on one of them is
// too small for the library underneath to thread: gonum splits a 100 x 100 product four
// ways at most, and OpenBLAS gains nothing at that size (36 GFLOP/s on four threads
// against 37 on one). Issued one after the other, the members therefore ran on little
// more than one core whatever GOMAXPROCS said -- 2.2x on 16 threads, measured on a whole
// sector solve. The contract already says what makes the fan-out safe: the c[i] of one
// batch do not overlap, so each member accumulates into storage no other member touches
// and the result is bit for bit the serial loop's.
func (g Gonum) GemmMatBatched(transA bool, alpha float64, a []DeviceMat, b []BlockView, beta float64, c []BlockView) {
	flops := 0.0
	for i := range a {
		rows, cols := a[i].Dims()
		flops += 2 * float64(rows) * float64(cols) * float64(b[i].Cols)
	}
	forEachMember(len(a), flops, func(i int) {
		g.GemmMat(transA, alpha, a[i], b[i], beta, c[i])
	})
}

// gemmBatched is the host half of GemmBatch: the same fan-out over panel-panel products.
// It is not exported as the BatchedGemm capability because the device backends embed
// Gonum and would inherit it for vectors that are not host slices.
func (g Gonum) gemmBatched(transA, transB bool, alpha float64, a, b []BlockView, beta float64, c []BlockView) {
	flops := 0.0
	for i := range a {
		k := a[i].Cols
		if transA {
			k = a[i].Rows
		}
		flops += 2 * float64(c[i].Rows) * float64(c[i].Cols) * float64(k)
	}
	forEachMember(len(a), flops, func(i int) {
		g.Gemm(transA, transB, alpha, a[i], b[i], beta, c[i])
	})
}

// HostBatchMinFlops is the size of a batch, in floating-point operations, below which its
// members are issued on the calling goroutine: starting the workers costs tens of
// microseconds, which is more than a batch this small takes. A variable so that a test
// can send a small batch down the concurrent path.
var HostBatchMinFlops = 4e6

// blasSerial holds the BLAS underneath to one thread per call until the function it
// returns is called. The pure-Go engine has no thread count to set; openblas.go replaces
// this, because a threaded OpenBLAS entered from GOMAXPROCS goroutines at once would run
// GOMAXPROCS times its own thread count.
var blasSerial = func() (restore func()) { return func() {} }

// blasWorker does the same from inside one worker, for a BLAS whose thread count belongs
// to the calling thread rather than to the process; the function it returns undoes it as
// the worker leaves. hostPool is false when neither hook can hold the BLAS to one thread,
// and the members then run on the calling goroutine with the BLAS threading each of them.
var (
	blasWorker = func() (leave func()) { return func() {} }
	hostPool   = true
)

// forEachMember calls f(i) for every i in [0, n), on GOMAXPROCS workers when the batch is
// worth it. The callers guarantee that the members write disjoint storage, so the order
// they run in is free. Members are claimed in runs from a shared counter rather than
// dealt out up front, because a batch may mix cheap and expensive members. A panic in a
// member is raised again on the calling goroutine, where a caller's recover can see it.
func forEachMember(n int, flops float64, f func(i int)) {
	workers := min(runtime.GOMAXPROCS(0), n)
	if workers < 2 || flops < HostBatchMinFlops || !hostPool {
		for i := range n {
			f(i)
		}
		return
	}
	defer blasSerial()()
	run := max(1, n/(8*workers))
	var (
		next     atomic.Int64
		wg       sync.WaitGroup
		failOnce sync.Once
		failure  any
	)
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			defer func() {
				if r := recover(); r != nil {
					failOnce.Do(func() { failure = r })
					next.Store(int64(n)) // let the other workers run out
				}
			}()
			defer blasWorker()()
			for {
				lo := int(next.Add(int64(run))) - run
				if lo >= n {
					return
				}
				for i := lo; i < min(lo+run, n); i++ {
					f(i)
				}
			}
		}()
	}
	wg.Wait()
	if failure != nil {
		panic(failure)
	}
}

func (Gonum) GemvN(alpha float64, a DeviceMat, x, y Vector) {
	blas64.Gemv(blas.NoTrans, alpha, a.(hostMat).m.general(), vector(host(x)), 1, vector(host(y)))
}

func (Gonum) GemvT(alpha float64, a DeviceMat, x, y Vector) {
	blas64.Gemv(blas.Trans, alpha, a.(hostMat).m.general(), vector(host(x)), 1, vector(host(y)))
}

// SymEig dispatches to symEig, which build-tagged files may replace. The default
// (symEigGonum) is gonum's mat.EigenSym, i.e. LAPACK dsyev — QR iteration, and by
// far the slowest symmetric driver: measured at 2.4 GFLOP/s here, against 23.8
// GFLOP/s for the divide-and-conquer dsyevd on the same OpenBLAS. Since the
// projected Lanczos matrix reaches dim ~11600 for formic acid, where this is
// O(dim³), openblas.go swaps in LAPACKE_dsyevd.
func (Gonum) SymEig(a Mat) ([]float64, Mat) {
	if a.Rows != a.Cols {
		panic(fmt.Sprintf("backend: SymEig of a %d x %d matrix", a.Rows, a.Cols))
	}
	if a.Rows == 0 {
		return nil, NewMat(0, 0)
	}
	return symEig(a)
}

// symEig is the symmetric eigensolver behind Gonum.SymEig. Replaced in an init()
// by the build-tagged accelerated implementations.
var symEig = symEigGonum

// symEigGonum is the pure-Go reference: LAPACK dsyev via gonum's mat.EigenSym.
// Cross-implementation agreement is asserted against it.
func symEigGonum(a Mat) ([]float64, Mat) {
	n := a.Rows
	sym := mat.NewSymDense(n, nil)
	for i := range n {
		for j := i; j < n; j++ {
			sym.SetSym(i, j, a.At(i, j))
		}
	}
	var es mat.EigenSym
	if ok := es.Factorize(sym, true); !ok {
		panic("backend: symmetric eigendecomposition failed to converge")
	}
	evals := es.Values(nil)
	var ev mat.Dense
	es.VectorsTo(&ev)
	out := NewMat(n, n)
	for i := range n {
		for j := range n {
			out.Set(i, j, ev.At(i, j))
		}
	}
	return evals, out
}

// Ensure Gonum satisfies Backend.
var _ Backend = Gonum{}
