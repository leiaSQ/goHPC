// Package photonic puts the operator-block products of a backend.Backend on a
// reduced-precision matrix-vector unit and leaves everything else on the float64 host.
//
// An analog optical processor multiplies a batch of vectors by a resident matrix at a few
// effective bits. That is not enough to carry a solver, and it does not have to be: an
// iterative solver whose answer and convergence gate are formed in float64 can take its
// search directions from an inexact product (inexact Krylov, Jacobi-Davidson correction
// solves, iterative refinement). The Backend here is built for that division of labour.
// It is the host backend in every respect but one: while Reduced(true) is in force, the
// products with uploaded operator blocks (GemvN, GemvT, GemmMat, GemmMatBatched) are
// carried out by a Unit. A caller switches it on around the applies whose result is only a
// direction and off again for those that decide the answer; one operator, built once,
// serves both.
//
// The number format at the unit boundary is bfloat16 (1 sign, 8 exponent and 7 fraction
// bits: 8 significant bits), the interchange type of the one publicly documented
// programming interface for such hardware (the Q.ANT native computing toolkit; qant.go
// binds it under the `qant` build tag). Soft is the same arithmetic in software: it is the
// reference the binding is tested against and the way to run a whole calculation through
// the unit's number format where there is no device.
//
// Importing the package registers the backend "bfloat16" (Soft); a build with -tags qant
// also registers "qant".
package photonic

import (
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"runtime"
	"sync"
	"sync/atomic"
	"time"

	"github.com/leiaSQ/goHPC/backend"
	"gonum.org/v1/gonum/blas"
	"gonum.org/v1/gonum/blas/blas32"
)

// Encode rounds x to bfloat16, to nearest with ties to even. The rounding goes through
// float32, of which bfloat16 is the upper half. Magnitudes beyond the format's range
// become infinities and a NaN stays a NaN.
func Encode(x float64) uint16 { return encode32(float32(x)) }

func encode32(x float32) uint16 {
	b := math.Float32bits(x)
	if b&0x7fffffff > 0x7f800000 {
		return uint16(b>>16) | 0x0040 // NaN: keep it one, quiet
	}
	return uint16((b + 0x7fff + (b>>16)&1) >> 16)
}

// Decode returns the value of a bfloat16 number; every one is a float32, hence a float64.
func Decode(h uint16) float64 { return float64(decode32(h)) }

func decode32(h uint16) float32 { return math.Float32frombits(uint32(h) << 16) }

// Weights is a matrix resident on a Unit.
type Weights interface {
	Dims() (rows, cols int)
}

// Unit is a device that multiplies a batch of vectors by a resident matrix in bfloat16.
// Its methods may be called from several goroutines at once.
type Unit interface {
	// Name identifies the unit in reports.
	Name() string
	// Upload makes the row-major rows x cols matrix w resident.
	Upload(rows, cols int, w []uint16) (Weights, error)
	// Linear computes out = features * weightsᵀ: features is batches x cols and out is
	// batches x rows, both row-major, so each row of out is the weights times one row of
	// features.
	Linear(out, features []uint16, batches int, w Weights) error
	// Free releases a matrix made by Upload.
	Free(w Weights) error
	// Close gives the unit back.
	Close() error
}

// Soft is the unit in software: the product of the bfloat16 operands, accumulated in
// float32 and rounded to bfloat16 once on the way out. It has no noise, so it is the best
// an 8-bit unit could do, not a forecast of what a physical one does; Probe measures that.
type Soft struct{}

type softWeights struct {
	rows, cols int
	w          []float32
}

func (w *softWeights) Dims() (int, int) { return w.rows, w.cols }

func (Soft) Name() string { return "bfloat16 software unit" }

func (Soft) Upload(rows, cols int, w []uint16) (Weights, error) {
	if rows < 0 || cols < 0 || len(w) != rows*cols {
		return nil, fmt.Errorf("photonic: upload of %d values as a %dx%d matrix", len(w), rows, cols)
	}
	sw := &softWeights{rows: rows, cols: cols, w: make([]float32, len(w))}
	for i, h := range w {
		sw.w[i] = decode32(h)
	}
	return sw, nil
}

func (Soft) Linear(out, features []uint16, batches int, w Weights) error {
	sw, ok := w.(*softWeights)
	if !ok {
		return fmt.Errorf("photonic: weights of type %T were not uploaded to the software unit", w)
	}
	if batches < 0 || len(features) != batches*sw.cols || len(out) != batches*sw.rows {
		return fmt.Errorf("photonic: %d features and %d outputs for %d batches of a %dx%d matrix",
			len(features), len(out), batches, sw.rows, sw.cols)
	}
	if batches == 0 || sw.rows == 0 {
		return nil
	}
	if sw.cols == 0 {
		clear(out)
		return nil
	}
	// Pooled: a block-sparse operator issues these by the hundred thousand per apply, and
	// as garbage they would double the process's footprint.
	buf := softScratch.Get().(*[]float32)
	defer softScratch.Put(buf)
	if need := len(features) + len(out); cap(*buf) < need {
		*buf = make([]float32, need)
	}
	f, o := (*buf)[:len(features)], (*buf)[len(features):len(features)+len(out)]
	for i, h := range features {
		f[i] = decode32(h)
	}
	blas32.Gemm(blas.NoTrans, blas.Trans, 1,
		blas32.General{Rows: batches, Cols: sw.cols, Stride: sw.cols, Data: f},
		blas32.General{Rows: sw.rows, Cols: sw.cols, Stride: sw.cols, Data: sw.w},
		0, blas32.General{Rows: batches, Cols: sw.rows, Stride: sw.rows, Data: o})
	for i, v := range o {
		out[i] = encode32(v)
	}
	return nil
}

var softScratch = sync.Pool{New: func() any { return new([]float32) }}

func (Soft) Free(Weights) error { return nil }
func (Soft) Close() error       { return nil }

// Backend is the host backend with a Unit beside it. See the package comment.
type Backend struct {
	backend.Gonum
	unit    Unit
	reduced atomic.Bool

	products, elements, nanos atomic.Int64
}

// New returns a Backend whose reduced-precision products run on u. It starts exact.
func New(u Unit) *Backend { return &Backend{unit: u} }

// Unit returns the unit the reduced-precision products run on.
func (b *Backend) Unit() Unit { return b.unit }

// Reduced selects where the products with uploaded blocks are computed from now on: on
// the unit (true) or on the host in float64 (false). It returns the previous setting, so
// that a caller can restore it: defer be.Reduced(be.Reduced(true)). The setting belongs
// to the backend, not to the calling goroutine.
func (b *Backend) Reduced(on bool) (was bool) { return b.reduced.Swap(on) }

// Stats is the work a Backend has given its unit.
type Stats struct {
	Products int64         // products issued, one per block and call
	Elements int64         // elements read back from them
	Time     time.Duration // spent inside the unit, summed over the goroutines calling it
}

// UnitStats returns the work given to the unit so far.
func (b *Backend) UnitStats() Stats {
	return Stats{Products: b.products.Load(), Elements: b.elements.Load(), Time: time.Duration(b.nanos.Load())}
}

// mat is the Backend's DeviceMat: the host block, and its bfloat16 images on the unit,
// which are made the first time a reduced-precision product asks for them. A unit
// multiplies by the matrix it holds, so the transposed product needs a second image.
type mat struct {
	m    backend.Mat
	host backend.DeviceMat

	mu    sync.Mutex
	ready [2]bool
	w     [2]Weights // [0] the block, [1] its transpose; nil for a block of zeros
	scale float64    // the images hold m/scale, entries within [-1, 1]
}

func (a *mat) Dims() (int, int) { return a.m.Rows, a.m.Cols }

// weights returns the unit's image of a (transposed if trans) and the factor that image
// has to be multiplied by. A nil image is a block of zeros.
func (a *mat) weights(u Unit, trans bool) (Weights, float64) {
	k := 0
	if trans {
		k = 1
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.ready[k] {
		return a.w[k], a.scale
	}
	if !a.ready[1-k] {
		a.scale = absMax(a.m.Data)
	}
	if a.scale != 0 {
		rows, cols := a.m.Rows, a.m.Cols
		enc := make([]uint16, rows*cols)
		inv := 1 / a.scale
		if trans {
			for i := range rows {
				for j, v := range a.m.Data[i*cols : (i+1)*cols] {
					enc[j*rows+i] = Encode(v * inv)
				}
			}
			rows, cols = cols, rows
		} else {
			for i, v := range a.m.Data {
				enc[i] = Encode(v * inv)
			}
		}
		w, err := u.Upload(rows, cols, enc)
		if err != nil {
			panic(fmt.Errorf("photonic: %s: upload of a %dx%d block: %w", u.Name(), rows, cols, err))
		}
		a.w[k] = w
	}
	a.ready[k] = true
	return a.w[k], a.scale
}

// absMax returns the largest magnitude in x, or NaN if x holds one: a NaN must reach the
// result, not be scaled away.
func absMax(x []float64) float64 {
	s := 0.0
	for _, v := range x {
		if v != v {
			return math.NaN()
		}
		if v = math.Abs(v); v > s {
			s = v
		}
	}
	return s
}

func (b *Backend) UploadMat(m backend.Mat) backend.DeviceMat {
	return &mat{m: m, host: b.Gonum.UploadMat(m)}
}

func (b *Backend) FreeMat(a backend.DeviceMat) {
	m := a.(*mat)
	m.mu.Lock()
	defer m.mu.Unlock()
	for k, w := range m.w {
		if w != nil {
			if err := b.unit.Free(w); err != nil {
				panic(fmt.Errorf("photonic: %s: free of a block: %w", b.unit.Name(), err))
			}
		}
		m.w[k], m.ready[k] = nil, false
	}
}

func (b *Backend) GemvN(alpha float64, a backend.DeviceMat, x, y backend.Vector) {
	if !b.reduced.Load() {
		b.Gonum.GemvN(alpha, a.(*mat).host, x, y)
		return
	}
	b.unitGemm(false, alpha, a.(*mat), column(x), 1, column(y))
}

func (b *Backend) GemvT(alpha float64, a backend.DeviceMat, x, y backend.Vector) {
	if !b.reduced.Load() {
		b.Gonum.GemvT(alpha, a.(*mat).host, x, y)
		return
	}
	b.unitGemm(true, alpha, a.(*mat), column(x), 1, column(y))
}

func column(v backend.Vector) backend.BlockView {
	return backend.BlockView{V: v, Rows: v.Len(), Cols: 1, Ld: v.Len()}
}

func (b *Backend) GemmMat(transA bool, alpha float64, a backend.DeviceMat, x backend.BlockView, beta float64, c backend.BlockView) {
	if !b.reduced.Load() {
		b.Gonum.GemmMat(transA, alpha, a.(*mat).host, x, beta, c)
		return
	}
	b.unitGemm(transA, alpha, a.(*mat), x, beta, c)
}

// GemmMatBatched issues the members to the unit from GOMAXPROCS goroutines: the unit
// queues what it cannot run at once, and the encoding and decoding around each product
// is host work that scales with the cores.
func (b *Backend) GemmMatBatched(transA bool, alpha float64, a []backend.DeviceMat, x []backend.BlockView, beta float64, c []backend.BlockView) {
	if !b.reduced.Load() {
		hosts := make([]backend.DeviceMat, len(a))
		for i := range a {
			hosts[i] = a[i].(*mat).host
		}
		b.Gonum.GemmMatBatched(transA, alpha, hosts, x, beta, c)
		return
	}
	forEach(len(a), func(i int) { b.unitGemm(transA, alpha, a[i].(*mat), x[i], beta, c[i]) })
}

// forEach calls f(i) for i in [0, n) on up to GOMAXPROCS goroutines. A panic in one call
// is raised again on the calling goroutine.
func forEach(n int, f func(i int)) {
	workers := min(runtime.GOMAXPROCS(0), n)
	if workers < 2 {
		for i := range n {
			f(i)
		}
		return
	}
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
					next.Store(int64(n))
				}
			}()
			for {
				i := int(next.Add(1)) - 1
				if i >= n {
					return
				}
				f(i)
			}
		}()
	}
	wg.Wait()
	if failure != nil {
		panic(failure)
	}
}

var scratch = sync.Pool{New: func() any { return new([]uint16) }}

// unitGemm computes c := alpha*op(a)*x + beta*c with the product on the unit.
//
// Each column of x is divided by its largest magnitude and the block by its own, so what
// the unit is given lies within [-1, 1] whatever the operator's units are, and its
// rounding is relative to each column instead of to the largest one in the panel. The
// scales, alpha and the accumulation into c are float64.
func (b *Backend) unitGemm(transA bool, alpha float64, a *mat, x backend.BlockView, beta float64, c backend.BlockView) {
	nout, nin := a.m.Rows, a.m.Cols
	if transA {
		nout, nin = nin, nout
	}
	if x.Rows != nin || c.Rows != nout || x.Cols != c.Cols {
		panic(fmt.Sprintf("photonic: product of a %dx%d block with a %dx%d panel into a %dx%d one",
			nout, nin, x.Rows, x.Cols, c.Rows, c.Cols))
	}
	nb := c.Cols
	cs := b.HostSlice(c.V)
	if beta != 1 {
		for j := range nb {
			col := cs[j*c.Ld : j*c.Ld+nout]
			if beta == 0 {
				clear(col)
				continue
			}
			for i := range col {
				col[i] *= beta
			}
		}
	}
	if nb == 0 || nin == 0 || nout == 0 || alpha == 0 {
		return
	}
	w, wscale := a.weights(b.unit, transA)
	if w == nil {
		return
	}

	xs := b.HostSlice(x.V)
	buf := scratch.Get().(*[]uint16)
	defer scratch.Put(buf)
	if need := nb * (nin + nout); cap(*buf) < need {
		*buf = make([]uint16, need)
	}
	feat, out := (*buf)[:nb*nin], (*buf)[nb*nin:nb*(nin+nout)]
	scales := make([]float64, nb)
	work := false
	for j := range nb {
		col, row := xs[j*x.Ld:j*x.Ld+nin], feat[j*nin:(j+1)*nin]
		s := absMax(col)
		scales[j] = s
		if s == 0 {
			clear(row)
			continue
		}
		work = true
		inv := 1 / s
		for i, v := range col {
			row[i] = Encode(v * inv)
		}
	}
	if !work {
		return
	}
	t0 := time.Now()
	if err := b.unit.Linear(out, feat, nb, w); err != nil {
		panic(fmt.Errorf("photonic: %s: product of a %dx%d block with %d vectors: %w", b.unit.Name(), nout, nin, nb, err))
	}
	b.nanos.Add(int64(time.Since(t0)))
	b.products.Add(1)
	b.elements.Add(int64(nb * nout))
	for j := range nb {
		if scales[j] == 0 {
			continue
		}
		f := alpha * scales[j] * wscale
		col := cs[j*c.Ld : j*c.Ld+nout]
		for i, h := range out[j*nout : (j+1)*nout] {
			col[i] += f * Decode(h)
		}
	}
}

// Probe measures what a unit delivers on random products and writes one line per size:
// the time of an upload and of a product, and the error of the product against the exact
// product of the same bfloat16 operands, as a fraction of the largest output.
//
// The error is reported twice over. "bits" is the width of the uniform quantizer with the
// same root-mean-square error (step = 2*full scale/2^bits, error step/sqrt(12)), the
// figure a precision model of the unit takes. "noise" is the root-mean-square difference
// between two runs of the same product, divided by sqrt(2): zero for a deterministic
// unit, the read-out noise of a physical one.
func Probe(out io.Writer, u Unit, sizes []int, batches int, seed uint64) error {
	rng := rand.New(rand.NewPCG(seed, 0x9e3779b97f4a7c15))
	fmt.Fprintf(out, "unit: %s\n", u.Name())
	fmt.Fprintf(out, "%6s %7s %11s %11s %9s %10s %10s %6s %10s\n",
		"n", "batches", "upload/s", "product/s", "GFLOP/s", "rms/fs", "max/fs", "bits", "noise/fs")
	for _, n := range sizes {
		if n < 1 || batches < 1 {
			return fmt.Errorf("photonic: probe of %d batches at size %d", batches, n)
		}
		wt, ft := make([]uint16, n*n), make([]uint16, batches*n)
		for i := range wt {
			wt[i] = Encode(2*rng.Float64() - 1)
		}
		for i := range ft {
			ft[i] = Encode(2*rng.Float64() - 1)
		}
		t0 := time.Now()
		w, err := u.Upload(n, n, wt)
		if err != nil {
			return fmt.Errorf("photonic: probe upload at size %d: %w", n, err)
		}
		upload := time.Since(t0)

		const runs = 3
		var res [runs][]uint16
		best := time.Duration(math.MaxInt64)
		for r := range res {
			res[r] = make([]uint16, batches*n)
			t0 = time.Now()
			if err := u.Linear(res[r], ft, batches, w); err != nil {
				return fmt.Errorf("photonic: probe product at size %d: %w", n, err)
			}
			best = min(best, time.Since(t0))
		}
		if err := u.Free(w); err != nil {
			return fmt.Errorf("photonic: probe free at size %d: %w", n, err)
		}

		var fs, sum2, worst, rep2 float64
		for i := range batches {
			for j := range n {
				ref := 0.0
				for k := range n {
					ref += Decode(ft[i*n+k]) * Decode(wt[j*n+k])
				}
				fs = max(fs, math.Abs(ref))
				d := Decode(res[0][i*n+j]) - ref
				sum2 += d * d
				worst = max(worst, math.Abs(d))
				d = Decode(res[1][i*n+j]) - Decode(res[2][i*n+j])
				rep2 += d * d
			}
		}
		count := float64(batches * n)
		rms := math.Sqrt(sum2/count) / fs
		bits := math.Inf(1)
		if rms > 0 {
			bits = math.Log2(2 / (rms * math.Sqrt(12)))
		}
		fmt.Fprintf(out, "%6d %7d %11.3e %11.3e %9.3f %10.3e %10.3e %6.2f %10.3e\n",
			n, batches, upload.Seconds(), best.Seconds(), 2*count*float64(n)/best.Seconds()/1e9,
			rms, worst/fs, bits, math.Sqrt(rep2/count/2)/fs)
	}
	return nil
}

// names holds the backends this package has registered.
var names = map[string]bool{}

func register(name string, ctor func() backend.Backend) {
	names[name] = true
	backend.Register(name, ctor)
}

// Registered reports whether name is one of this package's backends. A program that
// chooses among backend.Available() by speed should leave these out and hand them out
// only when asked for by name: their float64 arithmetic is the host backend's, and
// constructing one may claim a device.
func Registered(name string) bool { return names[name] }

func init() {
	register("bfloat16", func() backend.Backend { return New(Soft{}) })
}
