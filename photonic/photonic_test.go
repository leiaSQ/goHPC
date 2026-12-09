package photonic

import (
	"math"
	"math/rand/v2"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/leiaSQ/goHPC/backend"
)

func TestEncodeDecode(t *testing.T) {
	// Values with at most 8 significant bits survive unchanged.
	for _, x := range []float64{0, 1, -1, 0.5, 1.5, 255, -255, 0x1.fep-20, 0x1.02p100, -0x1p-126} {
		if got := Decode(Encode(x)); got != x {
			t.Errorf("Decode(Encode(%g)) = %g", x, got)
		}
	}
	// Ties go to the even neighbour, everything else to the nearer one.
	for _, c := range []struct{ x, want float64 }{
		{256 + 1, 256}, {256 + 3, 256 + 4}, {256 + 5, 256 + 4}, {256 + 0.999, 256}, {256 + 1.001, 256 + 2},
		{-(256 + 1), -256}, {-(256 + 3), -(256 + 4)}, {511, 512},
	} {
		if got := Decode(Encode(c.x)); got != c.want {
			t.Errorf("Decode(Encode(%g)) = %g, want %g", c.x, got, c.want)
		}
	}
	if x := Decode(Encode(math.Inf(-1))); !math.IsInf(x, -1) {
		t.Errorf("-Inf became %g", x)
	}
	if x := Decode(Encode(1e300)); !math.IsInf(x, 1) {
		t.Errorf("1e300 became %g, want +Inf", x)
	}
	if x := Decode(Encode(math.NaN())); x == x {
		t.Errorf("NaN became %g", x)
	}
	if h := Encode(math.Copysign(0, -1)); h != 0x8000 {
		t.Errorf("Encode(-0) = %#04x", h)
	}
	rng := rand.New(rand.NewPCG(1, 2))
	for range 100000 {
		x := (2*rng.Float64() - 1) * math.Exp(40*(rng.Float64()-0.5))
		if e := math.Abs(Decode(Encode(x))-x) / math.Abs(x); e > 0x1p-8 {
			t.Fatalf("Encode(%g) is off by %.3g relative, more than half a unit in the 8th bit", x, e)
		}
	}
}

func randMat(rng *rand.Rand, rows, cols int) backend.Mat {
	m := backend.NewMat(rows, cols)
	for i := range m.Data {
		m.Data[i] = 3 * (2*rng.Float64() - 1)
	}
	return m
}

// panel returns a rows x cols column-major panel with leading dimension ld on be.
func panel(be backend.Backend, rng *rand.Rand, rows, cols, ld int) (backend.BlockView, []float64) {
	h := make([]float64, max(0, ld*(cols-1)+rows))
	for i := range h {
		h[i] = 5 * (2*rng.Float64() - 1)
	}
	return backend.BlockView{V: be.Upload(h), Rows: rows, Cols: cols, Ld: ld}, h
}

// TestExactModeIsTheHostBackend: until Reduced(true), every product is Gonum's, bit for bit.
func TestExactModeIsTheHostBackend(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	ref, be := backend.Gonum{}, New(Soft{})
	const rows, cols, nb = 13, 9, 4
	m := randMat(rng, rows, cols)
	a, ra := be.UploadMat(m), ref.UploadMat(m)
	if r, c := a.Dims(); r != rows || c != cols {
		t.Fatalf("Dims() = %d, %d", r, c)
	}
	for _, trans := range []bool{false, true} {
		nin, nout := cols, rows
		if trans {
			nin, nout = rows, cols
		}
		x, xh := panel(be, rng, nin, nb, nin+2)
		c, ch := panel(be, rng, nout, nb, nout+1)
		rc := backend.BlockView{V: ref.Upload(ch), Rows: nout, Cols: nb, Ld: nout + 1}
		rx := backend.BlockView{V: ref.Upload(xh), Rows: nin, Cols: nb, Ld: nin + 2}

		be.GemmMat(trans, 0.7, a, x, -0.3, c)
		ref.GemmMat(trans, 0.7, ra, rx, -0.3, rc)
		be.GemmMatBatched(trans, 1.1, []backend.DeviceMat{a}, []backend.BlockView{x}, 1, []backend.BlockView{c})
		ref.GemmMatBatched(trans, 1.1, []backend.DeviceMat{ra}, []backend.BlockView{rx}, 1, []backend.BlockView{rc})
		if trans {
			be.GemvT(2, a, x.Col(1), c.Col(2))
			ref.GemvT(2, ra, rx.Col(1), rc.Col(2))
		} else {
			be.GemvN(2, a, x.Col(1), c.Col(2))
			ref.GemvN(2, ra, rx.Col(1), rc.Col(2))
		}
		if got, want := be.Download(c.V), ref.Download(rc.V); !slices.Equal(got, want) {
			t.Errorf("trans=%t: exact mode differs from the host backend", trans)
		}
	}
	if s := be.UnitStats(); s.Products != 0 {
		t.Errorf("exact mode gave the unit %d products", s.Products)
	}
}

// bound returns, per element of alpha*op(m)*x, alpha * sum_k |m||x|: what the rounding
// errors of a product are proportional to.
func bound(m backend.Mat, trans bool, alpha float64, x []float64, nb, ld int) []float64 {
	nout, nin := m.Rows, m.Cols
	if trans {
		nout, nin = nin, nout
	}
	out := make([]float64, nb*nout)
	for j := range nb {
		for i := range nout {
			s := 0.0
			for k := range nin {
				e := m.At(i, k)
				if trans {
					e = m.At(k, i)
				}
				s += math.Abs(e * x[j*ld+k])
			}
			out[j*nout+i] = math.Abs(alpha) * s
		}
	}
	return out
}

// TestReducedModeWithinEightBits: on the unit a product is the float64 one to within the
// rounding of its two operands and of its result, three half-units in the 8th bit, plus
// the float32 accumulation. beta, alpha, the leading dimensions and the scales are exact.
func TestReducedModeWithinEightBits(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	ref, be := backend.Gonum{}, New(Soft{})
	if be.Reduced(true) {
		t.Fatal("a new backend starts reduced")
	}
	const rows, cols, nb = 37, 22, 5
	m := randMat(rng, rows, cols)
	a, ra := be.UploadMat(m), ref.UploadMat(m)
	var products int64
	for _, trans := range []bool{false, true} {
		nin, nout := cols, rows
		if trans {
			nin, nout = rows, cols
		}
		x, xh := panel(be, rng, nin, nb, nin+3)
		for i := range nin { // a column of zeros, and one six orders of magnitude smaller
			xh[2*(nin+3)+i] = 0
			xh[3*(nin+3)+i] *= 1e-6
		}
		be.Copy(x.V, be.Upload(xh))
		rx := backend.BlockView{V: ref.Upload(xh), Rows: nin, Cols: nb, Ld: nin + 3}
		check := func(what string, alpha float64, got, want backend.BlockView, cols int, x []float64, ld int) {
			t.Helper()
			g, w := be.Download(got.V), ref.Download(want.V)
			bd := bound(m, trans, alpha, x, cols, ld)
			worst := 0.0
			for j := range cols {
				for i := range nout {
					e, lim := math.Abs(g[j*got.Ld+i]-w[j*want.Ld+i]), 3.1*0x1p-8*bd[j*nout+i]
					if e > lim {
						t.Fatalf("%s trans=%t (%d,%d): off by %.3g, bound %.3g", what, trans, i, j, e, lim)
					}
					if bd[j*nout+i] > 0 {
						worst = max(worst, e/bd[j*nout+i])
					}
				}
			}
			if worst < 0x1p-14 {
				t.Errorf("%s trans=%t: worst error %.3g of the bound's scale: the product did not go through 8 bits", what, trans, worst)
			}
		}

		c, ch := panel(be, rng, nout, nb, nout+2)
		rc := backend.BlockView{V: ref.Upload(ch), Rows: nout, Cols: nb, Ld: nout + 2}
		be.GemmMat(trans, 0.7, a, x, -0.3, c)
		ref.GemmMat(trans, 0.7, ra, rx, -0.3, rc)
		check("GemmMat", 0.7, c, rc, nb, xh, nin+3)
		products++

		c, ch = panel(be, rng, nout, nb, nout)
		rc = backend.BlockView{V: ref.Upload(ch), Rows: nout, Cols: nb, Ld: nout}
		be.GemmMatBatched(trans, -2, []backend.DeviceMat{a}, []backend.BlockView{x}, 0, []backend.BlockView{c})
		ref.GemmMatBatched(trans, -2, []backend.DeviceMat{ra}, []backend.BlockView{rx}, 0, []backend.BlockView{rc})
		check("GemmMatBatched", -2, c, rc, nb, xh, nin+3)
		products++

		y, yh := panel(be, rng, nout, 1, nout)
		ry := backend.BlockView{V: ref.Upload(yh), Rows: nout, Cols: 1, Ld: nout}
		if trans {
			be.GemvT(1.5, a, x.Col(1), y.V)
			ref.GemvT(1.5, ra, rx.Col(1), ry.V)
		} else {
			be.GemvN(1.5, a, x.Col(1), y.V)
			ref.GemvN(1.5, ra, rx.Col(1), ry.V)
		}
		check("Gemv", 1.5, y, ry, 1, xh[nin+3:], nin+3)
		products++

		// A column of zeros costs nothing and leaves beta*c exactly.
		c, ch = panel(be, rng, nout, 1, nout)
		be.GemmMat(trans, 1, a, x.ColRange(2, 3), 0.5, c)
		for i, v := range be.Download(c.V) {
			if v != 0.5*ch[i] {
				t.Fatalf("trans=%t: a zero column changed element %d", trans, i)
			}
		}
	}
	if s := be.UnitStats(); s.Products != products {
		t.Errorf("unit did %d products, want %d", s.Products, products)
	}

	// A block of zeros has no image on the unit, and a NaN is not scaled away.
	z := be.UploadMat(backend.NewMat(4, 3))
	x, _ := panel(be, rng, 3, 2, 3)
	c, ch := panel(be, rng, 4, 2, 4)
	be.GemmMat(false, 1, z, x, 1, c)
	if !slices.Equal(be.Download(c.V), ch) {
		t.Error("a block of zeros changed the output")
	}
	xn := be.Upload([]float64{1, math.NaN(), 2})
	y := be.Alloc(rows)
	be.GemvT(1, a, be.Alloc(rows), be.Alloc(cols)) // exercises the zero-vector path on a
	small := be.UploadMat(randMat(rng, rows, 3))
	be.GemvN(1, small, xn, y)
	if v := be.Download(y)[0]; v == v {
		t.Errorf("a NaN in the input gave %g", v)
	}
	be.FreeMat(a)
	be.FreeMat(small)
	be.FreeMat(z)

	if !be.Reduced(false) {
		t.Error("Reduced(false) did not report the reduced setting")
	}
}

// TestBatchedMembersRunConcurrently sends a batch wide enough to be shared out, and checks
// it against the members issued one by one.
func TestBatchedMembersRunConcurrently(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 8))
	be := New(Soft{})
	be.Reduced(true)
	const n, nb, members = 24, 3, 40
	as := make([]backend.DeviceMat, members)
	xs, cs, ds := make([]backend.BlockView, members), make([]backend.BlockView, members), make([]backend.BlockView, members)
	for i := range as {
		as[i] = be.UploadMat(randMat(rng, n, n))
		xs[i], _ = panel(be, rng, n, nb, n)
		var h []float64
		cs[i], h = panel(be, rng, n, nb, n)
		ds[i] = backend.BlockView{V: be.Upload(h), Rows: n, Cols: nb, Ld: n}
	}
	be.GemmMatBatched(false, 1, as, xs, 1, cs)
	for i := range as {
		be.GemmMat(false, 1, as[i], xs[i], 1, ds[i])
		if !slices.Equal(be.Download(cs[i].V), be.Download(ds[i].V)) {
			t.Fatalf("member %d of the batch differs from the single product", i)
		}
	}
}

func TestProbeReportsEightBits(t *testing.T) {
	var sb strings.Builder
	if err := Probe(&sb, Soft{}, []int{16, 96}, 4, 1); err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(sb.String()), "\n")
	if len(lines) != 4 {
		t.Fatalf("probe wrote %d lines:\n%s", len(lines), sb.String())
	}
	for _, ln := range lines[2:] {
		f := strings.Fields(ln)
		bits, err := strconv.ParseFloat(f[7], 64)
		if err != nil {
			t.Fatalf("bits column of %q: %v", ln, err)
		}
		// bfloat16 rounds relative to each value, a uniform quantizer relative to full
		// scale, so the equivalent width is somewhat above the format's 8 significant bits.
		if bits < 8 || bits > 12 {
			t.Errorf("software unit probes at %.2f equivalent bits:\n%s", bits, sb.String())
		}
		if f[8] != "0.000e+00" {
			t.Errorf("software unit is not repeatable: noise %s", f[8])
		}
	}
	if err := Probe(&sb, Soft{}, []int{0}, 4, 1); err == nil {
		t.Error("a probe of size 0 was accepted")
	}
}

func TestRegistered(t *testing.T) {
	be, err := backend.New("bfloat16")
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := be.(*Backend); !ok {
		t.Fatalf("backend \"bfloat16\" is a %T", be)
	}
	if !Registered("bfloat16") || Registered("gonum") {
		t.Error("Registered does not tell this package's backends from the others")
	}
	if _, ok := be.(backend.HostData); !ok {
		t.Error("the backend's vectors are host slices, and it does not say so")
	}
}
