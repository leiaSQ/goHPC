//go:build qant

package photonic

import (
	"math"
	"math/rand/v2"
	"os"
	"strconv"
	"strings"
	"testing"

	"github.com/leiaSQ/goHPC/backend"
)

// openNPU opens the unit the tests run on: GOHPC_QANT_NPU, or the first suitable one. A
// build with -tags qant is a statement that there is one (the toolkit's cpu-backend
// variant counts), so not finding it is a failure, not a skip.
func openNPU(t *testing.T) *NPU {
	t.Helper()
	id := AutoNPU
	if s := os.Getenv("GOHPC_QANT_NPU"); s != "" {
		n, err := strconv.Atoi(s)
		if err != nil {
			t.Fatalf("GOHPC_QANT_NPU=%q: %v", s, err)
		}
		id = n
	}
	u, err := Open(id)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := u.Close(); err != nil {
			t.Error(err)
		}
	})
	t.Log(u.Name())
	return u
}

// TestNPULinearAgainstSoftware: the toolkit's product is features * weightsᵀ in bfloat16,
// with the shapes and the layout the binding assumes. The software unit is the reference;
// the tolerance is three half-units in the 8th bit of sum |f||w| unless
// GOHPC_QANT_TOL (a fraction of that sum) says what the hardware at hand delivers.
func TestNPULinearAgainstSoftware(t *testing.T) {
	u := openNPU(t)
	tol := 3 * 0x1p-8
	if s := os.Getenv("GOHPC_QANT_TOL"); s != "" {
		v, err := strconv.ParseFloat(s, 64)
		if err != nil || v <= 0 {
			t.Fatalf("GOHPC_QANT_TOL=%q is not a tolerance", s)
		}
		tol = v
	}
	rng := rand.New(rand.NewPCG(11, 12))
	for _, d := range []struct{ rows, cols, batches int }{{1, 1, 1}, {3, 5, 2}, {64, 17, 9}, {100, 100, 32}, {7, 300, 1}} {
		wt, ft := make([]uint16, d.rows*d.cols), make([]uint16, d.batches*d.cols)
		for i := range wt {
			wt[i] = Encode(2*rng.Float64() - 1)
		}
		for i := range ft {
			ft[i] = Encode(2*rng.Float64() - 1)
		}
		w, err := u.Upload(d.rows, d.cols, wt)
		if err != nil {
			t.Fatal(err)
		}
		if r, c := w.Dims(); r != d.rows || c != d.cols {
			t.Fatalf("Dims() = %d, %d, want %d, %d", r, c, d.rows, d.cols)
		}
		got := make([]uint16, d.batches*d.rows)
		if err := u.Linear(got, ft, d.batches, w); err != nil {
			t.Fatal(err)
		}
		sw, _ := Soft{}.Upload(d.rows, d.cols, wt)
		want := make([]uint16, len(got))
		if err := (Soft{}).Linear(want, ft, d.batches, sw); err != nil {
			t.Fatal(err)
		}
		for i := range d.batches {
			for j := range d.rows {
				scale := 0.0
				for k := range d.cols {
					scale += math.Abs(Decode(ft[i*d.cols+k]) * Decode(wt[j*d.cols+k]))
				}
				g, s := Decode(got[i*d.rows+j]), Decode(want[i*d.rows+j])
				if e := math.Abs(g - s); !(e <= tol*scale) {
					t.Fatalf("%dx%d weights, batch %d, output %d: NPU %g, software %g, off by %.3g of sum|f||w| (tolerance %.3g)",
						d.rows, d.cols, i, j, g, s, e/scale, tol)
				}
			}
		}
		if err := u.Linear(got[:1], ft, d.batches+1, w); err == nil {
			t.Error("a product with the wrong number of features was accepted")
		}
		if err := u.Free(w); err != nil {
			t.Fatal(err)
		}
		if err := u.Linear(got, ft, d.batches, w); err == nil {
			t.Error("a product with freed weights was accepted")
		}
	}
}

// TestNPUBackendAndProbe runs the registered backend's reduced-precision product against
// the host's, and the probe.
func TestNPUBackendAndProbe(t *testing.T) {
	u := openNPU(t)
	rng := rand.New(rand.NewPCG(13, 14))
	ref, be := backend.Gonum{}, New(u)
	be.Reduced(true)
	const rows, cols, nb = 48, 31, 6
	m := randMat(rng, rows, cols)
	a, ra := be.UploadMat(m), ref.UploadMat(m)
	for _, trans := range []bool{false, true} {
		nin, nout := cols, rows
		if trans {
			nin, nout = rows, cols
		}
		x, xh := panel(be, rng, nin, nb, nin)
		c, ch := panel(be, rng, nout, nb, nout)
		rx := backend.BlockView{V: ref.Upload(xh), Rows: nin, Cols: nb, Ld: nin}
		rc := backend.BlockView{V: ref.Upload(ch), Rows: nout, Cols: nb, Ld: nout}
		be.GemmMat(trans, 1, a, x, 1, c)
		ref.GemmMat(trans, 1, ra, rx, 1, rc)
		g, w := be.Download(c.V), ref.Download(rc.V)
		num, den := 0.0, 0.0
		for i := range g {
			num += (g[i] - w[i]) * (g[i] - w[i])
			den += (w[i] - ch[i]) * (w[i] - ch[i])
		}
		rel := math.Sqrt(num / den)
		t.Logf("trans=%t: product off by %.3g relative (root mean square)", trans, rel)
		if !(rel < 0.25) {
			t.Errorf("trans=%t: the NPU's product is not the block's: relative error %.3g", trans, rel)
		}
	}
	be.FreeMat(a)

	var sb strings.Builder
	if err := Probe(&sb, u, []int{16, 64, 256}, 8, 1); err != nil {
		t.Fatal(err)
	}
	t.Log("\n" + sb.String())
}
