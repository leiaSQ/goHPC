//go:build openblas

package backend

import (
	"math/rand"
	"runtime"
	"testing"
)

// An OpenMP OpenBLAS reads its thread count from the calling thread, so a pool worker has
// to set its own thread to one and put it back, and no other thread may notice. Needs an
// OpenMP runtime in the process: a pthreads OpenBLAS has none unless one is preloaded
// (LD_PRELOAD=libgomp.so.1), and the test skips without it.
func TestOMPWorkerHoldsOnlyItsOwnThreadAtOne(t *testing.T) {
	if !ompInit() {
		t.Skip("no OpenMP runtime in this process")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	before := ompThreads()
	leave := ompWorker()
	if got := ompThreads(); got != 1 {
		t.Fatalf("inside the worker the thread runs %d OpenMP threads, want 1", got)
	}
	elsewhere := make(chan int)
	go func() {
		runtime.LockOSThread() // this goroutine holds one thread, so that one is another
		defer runtime.UnlockOSThread()
		elsewhere <- ompThreads()
	}()
	if got := <-elsewhere; got != before {
		t.Fatalf("another thread sees %d OpenMP threads while a worker is active, want %d", got, before)
	}
	leave()
	if got := ompThreads(); got != before {
		t.Fatalf("after the worker left its thread runs %d OpenMP threads, want %d", got, before)
	}
}

// The pool with the OpenMP hook installed gives the loop's answer and leaves the calling
// thread's setting alone.
func TestGemmMatBatchedUnderOMPWorker(t *testing.T) {
	if !ompInit() {
		t.Skip("no OpenMP runtime in this process")
	}
	oldWorker, oldMin := blasWorker, HostBatchMinFlops
	blasWorker, HostBatchMinFlops = ompWorker, 0
	defer func() { blasWorker, HostBatchMinFlops = oldWorker, oldMin }()
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	before := ompThreads()

	be := Gonum{}
	rng := rand.New(rand.NewSource(7))
	const members, rows, cols, width = 64, 40, 30, 5
	a := make([]DeviceMat, members)
	b := make([]BlockView, members)
	got := make([]BlockView, members)
	want := make([]BlockView, members)
	for i := range members {
		m := NewMat(rows, cols)
		for k := range m.Data {
			m.Data[k] = rng.NormFloat64()
		}
		a[i] = be.UploadMat(m)
		in := make([]float64, cols*width)
		for k := range in {
			in[k] = rng.NormFloat64()
		}
		b[i] = BlockView{V: be.Upload(in), Rows: cols, Cols: width, Ld: cols}
		got[i] = BlockView{V: be.Upload(make([]float64, rows*width)), Rows: rows, Cols: width, Ld: rows}
		want[i] = BlockView{V: be.Upload(make([]float64, rows*width)), Rows: rows, Cols: width, Ld: rows}
		be.GemmMat(false, 1, a[i], b[i], 0, want[i])
	}
	be.GemmMatBatched(false, 1, a, b, 0, got)
	for i := range members {
		g, w := be.Download(got[i].V), be.Download(want[i].V)
		for k := range w {
			if g[k] != w[k] {
				t.Fatalf("member %d element %d: pool %v, loop %v", i, k, g[k], w[k])
			}
		}
	}
	if after := ompThreads(); after != before {
		t.Fatalf("the calling thread runs %d OpenMP threads after the pool, was %d", after, before)
	}
}
