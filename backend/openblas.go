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

// Declared here rather than taken from OpenBLAS's cblas.h, which disagrees with the
// cblas.h gonum/netlib bundles for its own cgo (see openblas_symeig.go).
extern void openblas_set_num_threads(int num_threads);
extern int openblas_get_num_threads(void);

static void gohpc_blas_set_threads(int n) { openblas_set_num_threads(n); }
*/
import "C"

import (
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
	blasSerial = openblasSerial
}

// OpenBLAS's thread count is one setting for the whole process, so the sections that hold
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
