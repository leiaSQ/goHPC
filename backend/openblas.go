//go:build openblas

// This file makes the Gonum backend multicore: with the `openblas` build tag,
// gonum's BLAS and LAPACK engines are swapped for OpenBLAS via gonum/netlib, so
// every blas64/lapack64 call the solver already issues (GEMV in the mat-vec,
// AXPY/DOT in Lanczos, DSYEV in SymEig) runs on threaded OpenBLAS. The Gonum type
// and all solver code are unchanged — only the engine underneath differs — so the
// pure-Go reference and the OpenBLAS build share one code path.
//
// Link flags are declared here (not in netlib, which leaves library selection to
// the build) and propagate to the final link. Uses the LP64 (32-bit int)
// libraries that gonum/netlib expects, not the ILP64 (`*64_`) variants.
package backend

/*
#cgo LDFLAGS: -lopenblas -llapacke
#cgo linux LDFLAGS: -ldl

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dlfcn.h>

// Declared here rather than taken from OpenBLAS's cblas.h, which disagrees with the
// cblas.h gonum/netlib bundles for its own cgo (see openblas_symeig.go).
extern void openblas_set_num_threads(int num_threads);
extern int openblas_get_num_threads(void);
extern int openblas_get_parallel(void);

static void gohpc_blas_set_threads(int n) { openblas_set_num_threads(n); }

// The OpenMP runtime of an OpenMP-threaded OpenBLAS, looked up in the running process so
// that a build against a pthreads OpenBLAS links none.
static void (*gohpc_omp_set)(int);
static int (*gohpc_omp_get)(void);

static int gohpc_omp_init(void) {
	gohpc_omp_set = (void (*)(int))dlsym(RTLD_DEFAULT, "omp_set_num_threads");
	gohpc_omp_get = (int (*)(void))dlsym(RTLD_DEFAULT, "omp_get_max_threads");
	return gohpc_omp_set != 0 && gohpc_omp_get != 0;
}

static int gohpc_omp_threads(void) { return gohpc_omp_get(); }
static void gohpc_omp_set_threads(int n) { gohpc_omp_set(n); }
*/
import "C"

import (
	"runtime"
	"sync"

	"gonum.org/v1/gonum/blas/blas64"
	"gonum.org/v1/gonum/lapack/lapack64"
	blasnetlib "gonum.org/v1/netlib/blas/netlib"
	lapacknetlib "gonum.org/v1/netlib/lapack/netlib"
)

func init() {
	blas64.Use(blasnetlib.Implementation{})
	lapack64.Use(lapacknetlib.Implementation{})
	// The same host backend under the name the build goes by, so that a program can ask
	// for OpenBLAS and be refused by a build that does not have it.
	Register("openblas", func() Backend { return Gonum{} })
	switch {
	case C.openblas_get_parallel() != openblasOpenMP:
		blasSerial = openblasSerial
	case ompInit():
		blasWorker = ompWorker
	default:
		hostPool = false
	}
}

// openblasOpenMP is openblas_get_parallel's answer for an OpenMP-threaded library (0 is
// sequential, 1 is pthreads).
const openblasOpenMP = 2

// A pthreads OpenBLAS's thread count is one setting for the whole process, so the sections that hold
// it at one are counted: the first to enter records the count and lowers it, the last to
// leave puts it back. A BLAS call made from elsewhere in the meantime runs on one thread
// too, which costs that call its speed and nothing else.
var (
	serialMu      sync.Mutex
	serialDepth   int
	serialThreads C.int
)

func openblasSerial() (restore func()) {
	serialMu.Lock()
	if serialDepth == 0 {
		serialThreads = C.openblas_get_num_threads()
		C.gohpc_blas_set_threads(1)
	}
	serialDepth++
	serialMu.Unlock()
	return func() {
		serialMu.Lock()
		serialDepth--
		if serialDepth == 0 {
			C.gohpc_blas_set_threads(serialThreads)
		}
		serialMu.Unlock()
	}
}

// An OpenMP OpenBLAS takes its thread count from the OpenMP runtime on every call, as the
// calling thread sees it, and openblas_set_num_threads does not change that: under
// openblasSerial each worker would still run a full team, and 0.3.26 crashes once the
// teams outgrow its buffer table. The count is the calling thread's own setting, so each
// worker pins its goroutine to a thread, sets that thread to one and puts it back on the
// way out. Nothing outside the pool is touched.
func ompInit() bool { return C.gohpc_omp_init() != 0 }

func ompThreads() int { return int(C.gohpc_omp_threads()) }

func ompWorker() (leave func()) {
	runtime.LockOSThread()
	threads := C.gohpc_omp_threads()
	C.gohpc_omp_set_threads(1)
	return func() {
		C.gohpc_omp_set_threads(threads)
		runtime.UnlockOSThread()
	}
}
