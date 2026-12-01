package backend

import (
	"math/rand"
	"runtime"
	"testing"
)

// fakeMat is a DeviceMat with the given dims and no storage.
type fakeMat struct{ r, c int }

func (f fakeMat) Dims() (int, int) { return f.r, f.c }

// TestPlanBatchesDisjointWrites is the safety property the batched GEMM depends on:
// within a batch, no two blocks write to the same output offset. A batched GEMM runs
// its members concurrently and they accumulate, so a shared output would race and
// silently drop contributions.
func TestPlanBatchesDisjointWrites(t *testing.T) {
	// A block-structured operator with heavy write-offset collisions: several column
	// groups per row group, mixed shapes, and a diagonal block.
	var blocks []Block
	for gr := range 5 {
		for gc := 0; gc <= gr; gc++ {
			shape := fakeMat{4, 4}
			if gr%2 == 1 {
				shape = fakeMat{6, 4}
			}
			blocks = append(blocks, Block{A: shape, RowOff: gr * 10, ColOff: gc * 10, Diag: gr == gc})
		}
	}
	// Coupling blocks: many share a row offset.
	for gr := range 5 {
		for col := range 3 {
			blocks = append(blocks, Block{A: fakeMat{4, 1}, RowOff: gr * 10, ColOff: col, Diag: false})
		}
	}

	batches := PlanBatches(blocks)
	if len(batches) == 0 {
		t.Fatal("no batches produced")
	}

	seenN := map[int]bool{} // block index -> covered by an untransposed batch
	seenT := map[int]bool{}
	for bi, b := range batches {
		writes := map[int]int{}
		var r0, c0 int
		for i, idx := range b.Blocks {
			blk := blocks[idx]
			r, c := blk.A.Dims()
			if i == 0 {
				r0, c0 = r, c
			} else if r != r0 || c != c0 {
				t.Fatalf("batch %d mixes shapes: %dx%d and %dx%d", bi, r0, c0, r, c)
			}
			off := blk.RowOff
			if b.Trans {
				off = blk.ColOff
				if blk.Diag {
					t.Fatalf("batch %d: diagonal block %d appears in a transposed batch", bi, idx)
				}
				seenT[idx] = true
			} else {
				seenN[idx] = true
			}
			if prev, dup := writes[off]; dup {
				t.Errorf("batch %d (trans=%v): blocks %d and %d both write offset %d",
					bi, b.Trans, prev, idx, off)
			}
			writes[off] = idx
		}
	}

	// Every block must be applied exactly once untransposed, and off-diagonal blocks
	// exactly once transposed — the same coverage as the unbatched path.
	for i, blk := range blocks {
		if !seenN[i] {
			t.Errorf("block %d never applied untransposed", i)
		}
		if blk.Diag && seenT[i] {
			t.Errorf("diagonal block %d applied transposed", i)
		}
		if !blk.Diag && !seenT[i] {
			t.Errorf("off-diagonal block %d never applied transposed", i)
		}
	}
	t.Logf("%d blocks -> %d batches (unbatched would be %d calls)",
		len(blocks), len(batches), len(seenN)+len(seenT))
}

// TestPlanBatchesDeterministic: Go map iteration is randomized, so the plan must be
// sorted into a stable order or runs will differ in floating-point summation order.
func TestPlanBatchesDeterministic(t *testing.T) {
	var blocks []Block
	for gr := range 6 {
		for gc := 0; gc <= gr; gc++ {
			blocks = append(blocks, Block{A: fakeMat{3, 3}, RowOff: gr * 5, ColOff: gc * 5, Diag: gr == gc})
		}
	}
	first := PlanBatches(blocks)
	for range 20 {
		got := PlanBatches(blocks)
		if len(got) != len(first) {
			t.Fatalf("batch count varies: %d vs %d", len(got), len(first))
		}
		for i := range got {
			if got[i].Trans != first[i].Trans || len(got[i].Blocks) != len(first[i].Blocks) {
				t.Fatalf("batch %d differs across runs", i)
			}
			for j := range got[i].Blocks {
				if got[i].Blocks[j] != first[i].Blocks[j] {
					t.Fatalf("batch %d member %d differs across runs", i, j)
				}
			}
		}
	}
}

// TestPlanBatchesRejectsOverlappingWrites pins the grid precondition: two same-shaped blocks
// whose write offsets differ by less than a block would share rows inside one batch, which a
// backend that runs the members concurrently turns into lost updates.
func TestPlanBatchesRejectsOverlappingWrites(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Fatal("expected a panic for same-shaped blocks 5 rows apart and 10 rows tall")
		}
	}()
	PlanBatches([]Block{
		{A: fakeMat{10, 4}, RowOff: 0, ColOff: 0, Diag: true},
		{A: fakeMat{10, 4}, RowOff: 5, ColOff: 20, Diag: true},
	})
}

// TestGemmMatBatchedConcurrentMatchesLoop sends a planned batch down the host's worker pool
// and requires the result bit for bit equal to the members issued one at a time: every
// member writes its own row band, so the order they run in cannot show.
func TestGemmMatBatchedConcurrentMatchesLoop(t *testing.T) {
	old := HostBatchMinFlops
	HostBatchMinFlops = 0
	defer func() { HostBatchMinFlops = old }()
	prev := runtime.GOMAXPROCS(4)
	defer runtime.GOMAXPROCS(prev)

	be := Gonum{}
	rng := rand.New(rand.NewSource(7))
	const groups, nv, cols = 23, 9, 5
	n := groups * nv
	var blocks []Block
	for gr := range groups {
		for gc := 0; gc <= gr; gc++ {
			m := NewMat(nv, nv)
			for i := range m.Data {
				m.Data[i] = rng.NormFloat64()
			}
			blocks = append(blocks, Block{A: be.UploadMat(m), RowOff: gr * nv, ColOff: gc * nv, Diag: gr == gc})
		}
	}
	in := make(Vec, n*cols)
	for i := range in {
		in[i] = rng.NormFloat64()
	}
	apply := func(batched bool) Vec {
		x := BlockView{V: be.Upload(in), Rows: n, Cols: cols, Ld: n}
		y := BlockView{V: be.Alloc(n * cols), Rows: n, Cols: cols, Ld: n}
		for _, bt := range PlanBatches(blocks) {
			var sa []DeviceMat
			var sb, sc []BlockView
			for _, idx := range bt.Blocks {
				p := blocks[idx]
				sa = append(sa, p.A)
				if bt.Trans {
					sb, sc = append(sb, x.RowRange(p.RowOff, nv)), append(sc, y.RowRange(p.ColOff, nv))
				} else {
					sb, sc = append(sb, x.RowRange(p.ColOff, nv)), append(sc, y.RowRange(p.RowOff, nv))
				}
			}
			if batched {
				be.GemmMatBatched(bt.Trans, 1, sa, sb, 1, sc)
				continue
			}
			for i := range sa {
				be.GemmMat(bt.Trans, 1, sa[i], sb[i], 1, sc[i])
			}
		}
		return be.Download(y.V)
	}
	got, want := apply(true), apply(false)
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("element %d: batched %g != looped %g", i, got[i], want[i])
		}
	}
}

// TestGemmMatBatchedRaisesMemberPanic: a member that panics on a worker must panic on the
// calling goroutine, where the caller's recover is.
func TestGemmMatBatchedRaisesMemberPanic(t *testing.T) {
	old := HostBatchMinFlops
	HostBatchMinFlops = 0
	defer func() { HostBatchMinFlops = old }()
	prev := runtime.GOMAXPROCS(4)
	defer runtime.GOMAXPROCS(prev)

	be := Gonum{}
	good := BlockView{V: be.Alloc(4), Rows: 2, Cols: 2, Ld: 2}
	a := be.UploadMat(NewMat(2, 2))
	bad := BlockView{V: be.Alloc(9), Rows: 3, Cols: 3, Ld: 3} // 3 rows against a 2x2 block
	defer func() {
		if recover() == nil {
			t.Fatal("expected the member's shape panic on the calling goroutine")
		}
	}()
	out := func() BlockView { return BlockView{V: be.Alloc(4), Rows: 2, Cols: 2, Ld: 2} }
	be.GemmMatBatched(false, 1, []DeviceMat{a, a, a, a}, []BlockView{good, good, bad, good},
		1, []BlockView{out(), out(), out(), out()})
}
