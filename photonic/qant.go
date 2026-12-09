//go:build qant

// This file binds the Q.ANT native computing toolkit (Apache-2.0, C interface v2.5) as a
// Unit: one Native Processing Unit, its resident weight matrices and linear_fprop.
//
// The build needs the toolkit's headers, DLPack's (dlpack/dlpack.h, version 1.0 or later,
// for DLManagedTensorVersioned) and the toolkit's library, which the vendor package
// installs under its full version only, so it is named by the build, not here:
//
//	CGO_LDFLAGS="-l:libqant_native_computing_toolkit.so.2.5.0" go build -tags qant ./...
//
// The toolkit's `cpu-backend` variant is the same library without the hardware; a build
// against it exercises this file end to end.
package photonic

/*
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <dlpack/dlpack.h>
#include <qant_native_computing_toolkit.h>

// A 2D bfloat16 host tensor with its shape, strides and buffer in one C allocation chain.
typedef struct {
	DLManagedTensorVersioned t;
	int64_t shape[2];
	int64_t strides[2];
} gohpc_tensor;

// The toolkit takes its inputs through const pointers and does not say that it consumes
// them. The deleter does nothing, so either reading is safe: gohpc_tensor_free alone
// releases the buffer.
static void gohpc_tensor_keep(DLManagedTensorVersioned *self) { (void)self; }

// The buffer is page-aligned and a whole number of pages, which is what the toolkit's
// zero-copy path asks of host memory. Strides are given in full: DLPack 1.2 no longer
// lets a compact tensor leave them out.
static DLManagedTensorVersioned *gohpc_tensor_new(int64_t rows, int64_t cols) {
	gohpc_tensor *g = calloc(1, sizeof *g);
	if (!g) return NULL;
	size_t bytes = (size_t)rows * (size_t)cols * sizeof(uint16_t);
	size_t padded = (bytes + 4095) & ~(size_t)4095;
	if (padded == 0) padded = 4096;
	void *data = NULL;
	if (posix_memalign(&data, 4096, padded) != 0) {
		free(g);
		return NULL;
	}
	memset(data, 0, padded);
	g->shape[0] = rows;
	g->shape[1] = cols;
	g->strides[0] = cols;
	g->strides[1] = 1;
	g->t.version.major = DLPACK_MAJOR_VERSION;
	g->t.version.minor = DLPACK_MINOR_VERSION;
	g->t.deleter = gohpc_tensor_keep;
	g->t.dl_tensor.data = data;
	g->t.dl_tensor.device.device_type = kDLCPU;
	g->t.dl_tensor.ndim = 2;
	g->t.dl_tensor.dtype.code = kDLBfloat;
	g->t.dl_tensor.dtype.bits = 16;
	g->t.dl_tensor.dtype.lanes = 1;
	g->t.dl_tensor.shape = g->shape;
	g->t.dl_tensor.strides = g->strides;
	return &g->t;
}

static uint16_t *gohpc_tensor_data(DLManagedTensorVersioned *t) { return (uint16_t *)t->dl_tensor.data; }

static void gohpc_tensor_free(DLManagedTensorVersioned *t) {
	if (!t) return;
	free(t->dl_tensor.data);
	free(t); // t is the first member of its gohpc_tensor
}

// gohpc_tensor_read copies a rows x cols bfloat16 result into dst, row-major. It returns
// 0, or which of the things it relies on the tensor did not meet.
static int gohpc_tensor_read(const DLManagedTensorVersioned *t, uint16_t *dst, int64_t rows, int64_t cols) {
	const DLTensor *d = &t->dl_tensor;
	if (d->device.device_type != kDLCPU) return 1;
	if (d->dtype.code != kDLBfloat || d->dtype.bits != 16 || d->dtype.lanes != 1) return 2;
	if (d->ndim != 2 || d->shape[0] != rows || d->shape[1] != cols) return 3;
	if (rows == 0 || cols == 0) return 0;
	if (!d->data) return 4;
	const uint16_t *src = (const uint16_t *)((const char *)d->data + d->byte_offset);
	int64_t s0 = cols, s1 = 1;
	if (d->strides) {
		s0 = d->strides[0];
		s1 = d->strides[1];
	}
	if (s0 == cols && s1 == 1) {
		memcpy(dst, src, (size_t)rows * (size_t)cols * sizeof(uint16_t));
		return 0;
	}
	for (int64_t i = 0; i < rows; i++)
		for (int64_t j = 0; j < cols; j++)
			dst[i * cols + j] = src[i * s0 + j * s1];
	return 0;
}

// A tensor the toolkit returned is the caller's, and goes back through its own deleter.
static void gohpc_tensor_release(DLManagedTensorVersioned *t) {
	if (t && t->deleter) t->deleter(t);
}
*/
import "C"

import (
	"errors"
	"fmt"
	"os"
	"strconv"
	"unsafe"

	"github.com/leiaSQ/goHPC/backend"
)

// errToolkit stands for a failure the toolkit reported: it returns a status or a null
// pointer and prints the reason to the process's standard error.
var errToolkit = errors.New("the toolkit reported a failure (its reason is on standard error)")

// NPU is one Native Processing Unit, held by this process until Close.
type NPU struct {
	id   C.int32_t
	name string
}

type npuWeights struct {
	h          *C.QantMemoryHandle
	rows, cols int
}

func (w *npuWeights) Dims() (int, int) { return w.rows, w.cols }

// AutoNPU asks Open for the first unit that can do the work.
const AutoNPU = int(C.QANT_NATIVE_COMPUTING_TOOLKIT_AUTO_NPU_ID)

// Open takes the NPU with the given id (AutoNPU: the first suitable one) and checks that
// it offers what a Unit needs: matrix multiplication and resident memory.
func Open(id int) (*NPU, error) {
	if id < AutoNPU || id > 1<<30 {
		return nil, fmt.Errorf("photonic: NPU id %d is not valid", id)
	}
	u := &NPU{id: C.int32_t(id)}
	if C.init_npu(u.id) != 0 {
		return nil, fmt.Errorf("photonic: init of NPU %d: %w", id, errToolkit)
	}
	var caps [16]C.QantDeviceCapability
	var n C.size_t
	if C.get_capabilities(u.id, &caps[0], C.size_t(len(caps)), &n) != 0 {
		C.release_npu(u.id)
		return nil, fmt.Errorf("photonic: capabilities of NPU %d: %w", id, errToolkit)
	}
	var mul, mem bool
	for _, c := range caps[:min(int(n), len(caps))] {
		mul = mul || c == C.Mul
		mem = mem || c == C.MemHandling
	}
	if !mul || !mem {
		C.release_npu(u.id)
		return nil, fmt.Errorf("photonic: NPU %d lacks matrix multiplication (%t) or resident memory (%t)", id, mul, mem)
	}
	var info [C.QANT_NATIVE_COMPUTING_TOOLKIT_DEFAULT_CHAR_ARR_LENGTH]C.char
	u.name = "Q.ANT NPU"
	if id != AutoNPU {
		u.name += " " + strconv.Itoa(id)
	}
	// The driver description is a label only; a unit that does not give one still works.
	if C.get_driver_info(u.id, &info[0], C.size_t(len(info))) == 0 {
		info[len(info)-1] = 0
		if s := C.GoString(&info[0]); s != "" {
			u.name += " (" + s + ")"
		}
	}
	return u, nil
}

func (u *NPU) Name() string { return u.name }

func (u *NPU) Upload(rows, cols int, w []uint16) (Weights, error) {
	if rows < 1 || cols < 1 || len(w) != rows*cols {
		return nil, fmt.Errorf("photonic: upload of %d values as a %dx%d matrix", len(w), rows, cols)
	}
	t := C.gohpc_tensor_new(C.int64_t(rows), C.int64_t(cols))
	if t == nil {
		return nil, fmt.Errorf("photonic: no host memory for a %dx%d upload", rows, cols)
	}
	defer C.gohpc_tensor_free(t)
	copy(unsafe.Slice((*uint16)(unsafe.Pointer(C.gohpc_tensor_data(t))), len(w)), w)
	h := C.npu_upload(u.id, t, C.Weights)
	if h == nil {
		return nil, fmt.Errorf("npu_upload of a %dx%d matrix: %w", rows, cols, errToolkit)
	}
	return &npuWeights{h: h, rows: rows, cols: cols}, nil
}

func (u *NPU) Linear(out, features []uint16, batches int, w Weights) error {
	nw, ok := w.(*npuWeights)
	if !ok {
		return fmt.Errorf("photonic: weights of type %T were not uploaded to an NPU", w)
	}
	if batches < 0 || len(features) != batches*nw.cols || len(out) != batches*nw.rows {
		return fmt.Errorf("photonic: %d features and %d outputs for %d batches of a %dx%d matrix",
			len(features), len(out), batches, nw.rows, nw.cols)
	}
	if batches == 0 {
		return nil
	}
	if nw.h == nil {
		return errors.New("photonic: product with weights that were freed")
	}
	t := C.gohpc_tensor_new(C.int64_t(batches), C.int64_t(nw.cols))
	if t == nil {
		return fmt.Errorf("photonic: no host memory for %d batches of %d features", batches, nw.cols)
	}
	defer C.gohpc_tensor_free(t)
	copy(unsafe.Slice((*uint16)(unsafe.Pointer(C.gohpc_tensor_data(t))), len(features)), features)
	res := C.linear_fprop_preloaded_weights(t, nw.h)
	if res == nil {
		return fmt.Errorf("linear_fprop_preloaded_weights: %w", errToolkit)
	}
	defer C.gohpc_tensor_release(res)
	switch C.gohpc_tensor_read(res, (*C.uint16_t)(unsafe.Pointer(&out[0])), C.int64_t(batches), C.int64_t(nw.rows)) {
	case 0:
		return nil
	case 1:
		return errors.New("linear_fprop_preloaded_weights returned a tensor that is not in host memory")
	case 2:
		return errors.New("linear_fprop_preloaded_weights returned a tensor that is not bfloat16")
	case 3:
		return fmt.Errorf("linear_fprop_preloaded_weights returned a tensor that is not %dx%d", batches, nw.rows)
	default:
		return errors.New("linear_fprop_preloaded_weights returned a tensor without data")
	}
}

func (u *NPU) Free(w Weights) error {
	nw, ok := w.(*npuWeights)
	if !ok {
		return fmt.Errorf("photonic: weights of type %T were not uploaded to an NPU", w)
	}
	if nw.h == nil {
		return nil
	}
	h := nw.h
	nw.h = nil
	if C.npu_free(h) != 0 {
		return fmt.Errorf("npu_free: %w", errToolkit)
	}
	return nil
}

// Close releases the NPU for other processes. Weights still resident go with it.
func (u *NPU) Close() error {
	if C.release_npu(u.id) != 0 {
		return fmt.Errorf("photonic: release of NPU: %w", errToolkit)
	}
	return nil
}

// The backend "qant" opens the NPU named by GOHPC_QANT_NPU, or the first suitable one.
func init() {
	register("qant", func() backend.Backend {
		id := AutoNPU
		if s := os.Getenv("GOHPC_QANT_NPU"); s != "" {
			n, err := strconv.Atoi(s)
			if err != nil {
				panic(fmt.Sprintf("photonic: GOHPC_QANT_NPU=%q is not an NPU id", s))
			}
			id = n
		}
		u, err := Open(id)
		if err != nil {
			panic(err)
		}
		return New(u)
	})
}
