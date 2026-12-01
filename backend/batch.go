package backend

// Batched application of a block-sparse symmetric operator.
//
// The DIP/SIP secular matrices are stored as thousands of small dense blocks (27,725
// for formic acid's largest sector). Applying them one block at a time issues one BLAS
// call per block per Lanczos block-iteration — 11.1 M cuBLAS calls for one formic-acid
// sector, at ~16 µs of launch overhead each. That is the same failure mode as running
// GEMM-shaped work as level-1 calls, one level down: the arithmetic is trivial next to
// the dispatch.
//
// The blocks fall into few distinct shapes (17 for that sector), so most of them can be
// issued as one batched GEMM. The only hazard is the accumulation: blocks sharing a row
// band write the same rows of the output, and a batched GEMM runs its members
// concurrently. PlanBatches therefore guarantees that within a batch no two blocks
// write to the same offset — batches are formed per shape, taking at most one block per
// distinct write offset. For formic acid this collapses 55,097 calls into 1,002.

import (
	"fmt"
	"slices"
)

// Block is one resident operator block placed with its top-left corner at
// (RowOff, ColOff). A Diag block lies on the block diagonal and is applied once; an
// off-diagonal block is applied twice (once as A, once as Aᵀ) to realize the symmetric
// operator, exactly as the unbatched path does.
type Block struct {
	A              DeviceMat
	RowOff, ColOff int
	Diag           bool
}

// Batch is a set of same-shaped blocks that may be applied in one batched GEMM.
// Trans selects Aᵀ (the transposed half of the symmetric operator). Every block in the
// batch writes to a distinct output offset, so their accumulations cannot race.
//
// Blocks is sorted ascending. Callers that materialize the operator in contiguous block
// ranges (the device fill path) rely on that to select a batch's members for a range by
// binary search instead of scanning; see PlanBatches for why the order is free to choose.
type Batch struct {
	Trans  bool
	Blocks []int // indices into the Block slice PlanBatches was given
}

// PlanBatches groups blocks into batched-GEMM calls. The plan depends only on the
// operator's structure, so it is computed once when the operator is assembled.
//
// Output offset is RowOff for the untransposed application and ColOff for the
// transposed one. Blocks are bucketed by (shape, trans); within a bucket they are
// grouped by write offset, and batch j takes the j-th block from every offset group.
// The number of batches per bucket is therefore the largest number of blocks sharing
// any single write offset — which is what makes the batches as wide as possible while
// keeping every write disjoint.
//
// Distinct offsets are disjoint writes only if same-shaped blocks sit on a common grid: two
// write offsets of one bucket must be at least a block's write extent apart. That holds for
// an operator whose blocks span whole configuration groups, and it is checked here, because
// two members of a batch writing overlapping rows lose updates on every backend that runs
// the members concurrently — which now includes the host.
func PlanBatches(blocks []Block) []Batch {
	type key struct {
		rows, cols int
		trans      bool
	}
	// bucket → write offset → block indices sharing that offset
	buckets := map[key]map[int][]int{}
	order := []key{} // deterministic emission order

	add := func(k key, off, idx int) {
		byOff, ok := buckets[k]
		if !ok {
			byOff = map[int][]int{}
			buckets[k] = byOff
			order = append(order, k)
		}
		byOff[off] = append(byOff[off], idx)
	}

	for i, b := range blocks {
		rows, cols := b.A.Dims()
		add(key{rows, cols, false}, b.RowOff, i)
		if !b.Diag {
			add(key{rows, cols, true}, b.ColOff, i)
		}
	}

	var out []Batch
	for _, k := range order {
		byOff := buckets[k]
		// Widest offset group decides how many batches this bucket needs.
		depth := 0
		for _, idxs := range byOff {
			if len(idxs) > depth {
				depth = len(idxs)
			}
		}
		// Collect offsets in ascending order so the plan is reproducible across runs
		// (Go map iteration is randomized).
		offs := make([]int, 0, len(byOff))
		for off := range byOff {
			offs = append(offs, off)
		}
		slices.Sort(offs)
		extent := k.rows // rows written by the untransposed application
		if k.trans {
			extent = k.cols
		}
		for i := 1; i < len(offs); i++ {
			if offs[i]-offs[i-1] < extent {
				panic(fmt.Sprintf("backend: PlanBatches: %dx%d blocks write %d rows at offsets %d and %d, which overlap",
					k.rows, k.cols, extent, offs[i-1], offs[i]))
			}
		}

		// Deal each offset group's blocks across the depth batches in ONE pass over the members,
		// rather than re-scanning every offset once per batch. The old form was
		// O(depth × offsets) — it visited every (batch, offset) pair and discarded the ones where
		// that offset had no j-th block — while the members it actually emits number only
		// sum(len(idxs)). The two are the same when every offset group is full and diverge badly
		// when they are not: a bucket with one deep offset group and many shallow ones costs
		// depth × offsets visits to emit offsets + depth − 1 members. The production system's DIP sectors have
		// exactly that shape (a few heavily shared write offsets among tens of thousands of
		// singletons), and the plan is built once per sector on one core before any device work
		// starts.
		//
		// The emitted batches are unchanged, member for member: batch j still takes the j-th
		// block of every offset group that has one, appended in the same ascending-offset order,
		// and is then sorted by block index exactly as before.
		members := make([][]int, depth)
		for _, off := range offs {
			for j, idx := range byOff[off] {
				members[j] = append(members[j], idx)
			}
		}
		for j := range depth {
			// Members are collected in ascending WRITE-OFFSET order, which for the transposed
			// half is unrelated to block index. Sort them ascending by block index instead, so
			// callers that issue a batch restricted to a contiguous block range can find their
			// members by binary search rather than scanning every member of every batch. That
			// scan is O(ranges × members) and was the dominant cost of the production DIP apply
			// (job 14211868).
			//
			// Reordering is arithmetically free, which is the whole reason it is allowed here:
			// every block in a batch writes to a DISTINCT output offset (the invariant this
			// function exists to establish, asserted by TestJIIBatchPlanMatchesGateWalk), and
			// same-bucket blocks share a shape, so their output ranges are disjoint. Each member
			// computes C_i += A_i·B_i into storage no other member touches, so the order they
			// appear in the batch cannot change a single bit.
			slices.Sort(members[j])
			out = append(out, Batch{Trans: k.trans, Blocks: members[j]})
		}
	}
	return out
}
