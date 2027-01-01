package kernels

import (
	"fmt"
	"math"
	"math/rand/v2"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/duongbui234/vieneu-tts-go/internal/gguf"
)

// The ref functions are the parity oracle: plain float64 loops that share no
// code with any backend, the scalar one included.

func refDot(a, b []float32) (s float64) {
	for i := range a {
		s += float64(a[i]) * float64(b[i])
	}
	return s
}

func refMatVecQ8(w *gguf.Q8Matrix, x []float32) []float64 {
	y := make([]float64, w.Rows)
	for r := range w.Rows {
		for c, v := range x {
			i := r*w.Blocks + c/32
			y[r] += float64(w.Scales[i]) * float64(w.Qs[i][c%32]) * float64(v)
		}
	}
	return y
}

func refMatMulTranspose(x []float32, m int, w *gguf.F32Matrix) []float64 {
	y := make([]float64, 0, m*w.Rows)
	for i := range m {
		for n := range w.Rows {
			y = append(y, refDot(x[i*w.Cols:][:w.Cols], w.Data[n*w.Cols:]))
		}
	}
	return y
}

func refSoftmax(x []float64) []float64 {
	peak, sum := math.Inf(-1), 0.0
	for _, v := range x {
		peak = max(peak, v)
	}
	y := make([]float64, len(x))
	for i, v := range x {
		y[i] = math.Exp(v - peak)
		sum += y[i]
	}
	for i := range y {
		y[i] /= sum
	}
	return y
}

func refAttn(q, k, v []float32, start, end, headDim int, scale float64) []float64 {
	scores := make([]float64, end-start)
	for t := range scores {
		scores[t] = scale * refDot(q, k[(start+t)*headDim:][:headDim])
	}
	out := make([]float64, headDim)
	for t, p := range refSoftmax(scores) {
		for i := range out {
			out[i] += p * float64(v[(start+t)*headDim+i])
		}
	}
	return out
}

func refSiLU(x float64) float64 { return x / (1 + math.Exp(-x)) }
func refGELU(x float64) float64 { return x * 0.5 * math.Erfc(-x/math.Sqrt2) }

func wide(x []float32) []float64 {
	y := make([]float64, len(x))
	for i, v := range x {
		y[i] = float64(v)
	}
	return y
}

func randVec(rng *rand.Rand, n int, std float64) []float32 {
	x := make([]float32, n)
	for i := range x {
		x[i] = float32(rng.NormFloat64() * std)
	}
	return x
}

func randF32(rng *rand.Rand, rows, cols int) *gguf.F32Matrix {
	return &gguf.F32Matrix{Rows: rows, Cols: cols, Data: randVec(rng, rows*cols, 0.05)}
}

func randQ8(rng *rand.Rand, rows, cols int) *gguf.Q8Matrix {
	n := rows * cols / 32
	w := &gguf.Q8Matrix{Rows: rows, Cols: cols, Blocks: cols / 32, Scales: make([]float32, n), Qs: make([][32]int8, n)}
	for i := range w.Qs {
		w.Scales[i] = float32(0.0005 + 0.001*rng.Float64())
		for j := range w.Qs[i] {
			w.Qs[i][j] = int8(rng.IntN(256) - 128)
		}
	}
	return w
}

const (
	linearTol = 1e-5
	tol       = 1e-4
)

func check(t *testing.T, name string, got []float32, want []float64, maxAbs float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: got %d values, want %d", name, len(got), len(want))
	}
	var dot, gg, ww, worst float64
	at := 0
	for i, w := range want {
		g := float64(got[i])
		if d := math.Abs(g - w); !(d <= worst) { // also true for NaN
			worst, at = d, i
		}
		dot += g * w
		gg += g * g
		ww += w * w
	}
	if !(worst < maxAbs) {
		t.Errorf("%s: max abs error %g at %d (got %g, want %g), limit %g", name, worst, at, got[at], want[at], maxAbs)
	}
	if ww > 0 && !(dot/math.Sqrt(gg*ww) >= 0.999999) {
		t.Errorf("%s: cosine %v, want at least 0.999999", name, dot/math.Sqrt(gg*ww))
	}
}

func newTestPool(t testing.TB, threads int) *Pool {
	p := NewPool(threads)
	t.Cleanup(p.Close)
	return p
}

func TestBackend(t *testing.T) {
	if SIMDEnabled() != wantSIMD || KernelBackend() != wantBackend {
		t.Errorf("got SIMDEnabled()=%v KernelBackend()=%q, want %v %q", SIMDEnabled(), KernelBackend(), wantSIMD, wantBackend)
	}
}

// vecLens has every tail length of a 32-value unrolled loop, and real sizes.
func vecLens() []int {
	var lens []int
	for n := range 70 {
		lens = append(lens, n)
	}
	return append(lens, 127, 192, 255, 768, 1000, 1027)
}

func TestSIMDMatchesScalarParity(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	pools := []*Pool{nil, newTestPool(t, 1), newTestPool(t, 4)}

	t.Run("MatVecQ8F32", func(t *testing.T) {
		for _, d := range [][2]int{{3072, 768}, {768, 3072}, {768, 768}, {1, 32}, {2, 64}, {3, 96}, {7, 32}, {1027, 256}} {
			w, x := randQ8(rng, d[0], d[1]), randVec(rng, d[1], 1)
			want := refMatVecQ8(w, x)
			for _, p := range pools {
				y := randVec(rng, d[0], 1) // stale content must not matter
				MatVecQ8F32(p, w, x, y)
				check(t, fmt.Sprintf("%v threads=%d", d, p.Threads()), y, want, linearTol)
			}
		}
	})
	t.Run("MatVecQ8F32 extremes", func(t *testing.T) {
		w, x := randQ8(rng, 2, 64), make([]float32, 64)
		for i := range x {
			w.Qs[i/32][i%32] = -128
			w.Qs[2+i/32][i%32] = 127
			x[i] = 1
		}
		y := make([]float32, 2)
		MatVecQ8F32(nil, w, x, y)
		check(t, "saturated weights", y, refMatVecQ8(w, x), linearTol)
	})
	t.Run("MatVecF32", func(t *testing.T) {
		for _, d := range [][2]int{{1024, 768}, {768, 192}, {1, 1}, {2, 3}, {3, 17}, {5, 31}, {9, 40}, {131, 771}} {
			w, x := randF32(rng, d[0], d[1]), randVec(rng, d[1], 1)
			want := refMatMulTranspose(x, 1, w)
			for _, p := range pools {
				y := randVec(rng, d[0], 1)
				MatVecF32(p, w, x, y)
				check(t, fmt.Sprintf("%v threads=%d", d, p.Threads()), y, want, linearTol)
			}
		}
	})
	t.Run("MatMulF32Transpose", func(t *testing.T) {
		for _, d := range [][3]int{{64, 256, 1024}, {1, 64, 64}, {2, 5, 4}, {3, 33, 6}, {5, 47, 7}, {33, 100, 130}} { // M, K, N
			w, x := randF32(rng, d[2], d[1]), randVec(rng, d[0]*d[1], 1)
			want := refMatMulTranspose(x, d[0], w)
			for _, p := range pools {
				y := randVec(rng, d[0]*d[2], 1)
				MatMulF32Transpose(p, x, d[0], w, y)
				check(t, fmt.Sprintf("%v threads=%d", d, p.Threads()), y, want, linearTol)
			}
		}
	})
	t.Run("vectors", func(t *testing.T) {
		for _, n := range vecLens() {
			name := func(s string) string { return fmt.Sprintf("%s n=%d", s, n) }
			a, b := randVec(rng, n, 1), randVec(rng, n, 0.1)
			weight, bias := randVec(rng, n, 1), randVec(rng, n, 1)

			check(t, name("Dot"), []float32{Dot(a, b)}, []float64{refDot(a, b)}, linearTol)

			dst, want := slices.Clone(a), wide(a)
			for i := range want {
				want[i] += 0.3 * float64(b[i])
			}
			Axpy(dst, b, 0.3)
			check(t, name("Axpy"), dst, want, linearTol)

			var mean, sq, variance float64
			for _, v := range a {
				mean += float64(v) / float64(n)
				sq += float64(v) * float64(v) / float64(n)
			}
			for _, v := range a {
				variance += (float64(v) - mean) * (float64(v) - mean) / float64(n)
			}
			layer := make([]float64, n)
			for i, v := range a {
				want[i] = float64(v) / math.Sqrt(sq+1e-6) * float64(weight[i])
				layer[i] = (float64(v)-mean)/math.Sqrt(variance+1e-5)*float64(weight[i]) + float64(bias[i])
			}
			RMSNorm(dst, a, weight, 1e-6)
			check(t, name("RMSNorm"), dst, want, tol)
			LayerNorm(dst, a, weight, bias, 1e-5)
			check(t, name("LayerNorm"), dst, layer, tol)
			dst = slices.Clone(a)
			LayerNorm(dst, dst, weight, bias, 1e-5)
			check(t, name("LayerNorm aliased"), dst, layer, tol)

			for _, std := range []float64{1, 30} {
				dst = randVec(rng, n, std)
				want = refSoftmax(wide(dst))
				SoftmaxInPlace(dst)
				check(t, name("Softmax"), dst, want, 1e-6)
			}
			dst = randVec(rng, n, 1)
			for i := range dst {
				dst[i] -= 1000 // a zero in the padding of a tail would win
			}
			want = refSoftmax(wide(dst))
			SoftmaxInPlace(dst)
			check(t, name("Softmax negative"), dst, want, 1e-6)

			dst, want = randVec(rng, n, 4), make([]float64, n)
			gelu := slices.Clone(dst)
			for i, v := range dst {
				want[i] = refSiLU(float64(v)) * float64(b[i])
				layer[i] = refGELU(float64(v))
			}
			SiLUMulInPlace(dst, b)
			check(t, name("SiLUMul"), dst, want, 1e-5)
			GELUInPlace(gelu)
			check(t, name("GELU"), gelu, layer, 1e-5)
		}
	})
	t.Run("CausalAttnHead", func(t *testing.T) {
		for _, d := range [][3]int{{64, 0, 200}, {64, 37, 300}, {64, 5, 5}, {64, 3, 4}, {13, 1, 8}, {1, 0, 3}, {96, 0, 65}, {33, 2, 49}} { // headDim, start, end
			h, start, end := d[0], d[1], d[2]
			q, k, v := randVec(rng, h, 1), randVec(rng, h*(end+1), 1), randVec(rng, h*(end+1), 1)
			out, scores := randVec(rng, h, 1), randVec(rng, end-start+3, 1)
			scale := float32(1 / math.Sqrt(float64(h)))
			CausalAttnHead(q, k, v, out, scores, start, end, h, scale)
			check(t, fmt.Sprint(d), out, refAttn(q, k, v, start, end, h, float64(scale)), 1e-5)
		}
	})
}

func TestMatMulQ8F32Transpose(t *testing.T) {
	rng := rand.New(rand.NewPCG(17, 18))
	pools := []*Pool{nil, newTestPool(t, 1), newTestPool(t, 4)}
	// The first three are large enough for the pool at any M.
	for _, d := range [][2]int{{97, 768}, {37, 3072}, {21, 4128}, {1, 32}, {2, 64}, {3, 96}, {7, 32}, {131, 256}, {3, 0}} {
		rows, cols := d[0], d[1]
		w, x := randQ8(rng, rows, cols), randVec(rng, 64*cols, 1)
		var want []float64
		single := make([]float32, 64*rows)
		for i := range 64 {
			row := x[i*cols:][:cols]
			want = append(want, refMatVecQ8(w, row)...)
			MatVecQ8F32(nil, w, row, single[i*rows:][:rows])
		}
		for _, m := range []int{0, 1, 2, 3, 4, 5, 64} {
			for _, p := range pools {
				name := fmt.Sprintf("%v M=%d threads=%d", d, m, p.Threads())
				y := randVec(rng, m*rows, 1) // stale content must not matter
				MatMulQ8F32Transpose(p, x[:m*cols], m, w, y)
				check(t, name, y, want[:m*rows], linearTol)
				check(t, name+" against MatVecQ8F32", y, wide(single[:m*rows]), linearTol)
			}
		}
	}

	w, x := randQ8(rng, 5, 64), slices.Repeat([]float32{1}, 3*64)
	var want []float64
	for i := range w.Qs {
		w.Qs[i] = [32]int8(slices.Repeat([]int8{int8(127 - i%2*255)}, 32))
	}
	for range 3 {
		want = append(want, refMatVecQ8(w, x[:64])...)
	}
	y := make([]float32, 3*5)
	MatMulQ8F32Transpose(nil, x, 3, w, y)
	check(t, "saturated weights", y, want, linearTol)
}

func TestElementwiseSweep(t *testing.T) {
	var x []float32
	for v := -20.0; v <= 20; v += 1.0 / 512 {
		x = append(x, float32(v))
	}
	x = append(x, 0, 87, -87, 89, -89, 1000, -1000, 1e18, -1e18)
	ones := slices.Repeat([]float32{1}, len(x))
	gelu, silu := slices.Clone(x), slices.Clone(x)
	GELUInPlace(gelu)
	SiLUMulInPlace(silu, ones)
	for i, v := range x {
		for _, c := range []struct {
			name string
			got  float32
			want float64
		}{{"GELU", gelu[i], refGELU(float64(v))}, {"SiLU", silu[i], refSiLU(float64(v))}} {
			// Relative for large values, whose float32 spacing alone exceeds 1e-6.
			if limit := 1e-6 * max(1, math.Abs(c.want)); !(math.Abs(float64(c.got)-c.want) <= limit) {
				t.Errorf("%s(%g) = %g, want %g", c.name, v, c.got, c.want)
			}
		}
	}
	for _, v := range []float32{-math.MaxFloat32, math.MaxFloat32} {
		x := []float32{v}
		GELUInPlace(x)
		y := []float32{v}
		SiLUMulInPlace(y, []float32{1})
		for _, r := range []float32{x[0], y[0]} {
			if math.IsNaN(float64(r)) || math.IsInf(float64(r), 0) {
				t.Errorf("got %g for %g, want a finite value", r, v)
			}
		}
	}
}

func TestReLU(t *testing.T) {
	nan, inf := float32(math.NaN()), float32(math.Inf(1))
	values := []float32{1.5, -2, 0, nan, -1e-40, 1e-40, -inf, inf, -math.MaxFloat32, 3, -7}
	for n := range 40 {
		x := make([]float32, n+1)
		for i := range x {
			x[i] = values[(i+n)%len(values)]
		}
		ReLUInPlace(x[:n])
		for i, got := range x {
			v := values[(i+n)%len(values)]
			if i < n && v < 0 {
				v = 0
			}
			if got != v && (got == got || v == v) {
				t.Errorf("value %d of %d is %v, want %v", i, n, got, v)
			}
		}
	}
}

func TestSoftmaxExtremes(t *testing.T) {
	inf := float32(math.Inf(1))
	for n := 1; n <= 64; n++ {
		for hot := range n { // the only unmasked value, in every lane
			x := slices.Repeat([]float32{-inf}, n)
			x[hot] = -1e30
			SoftmaxInPlace(x)
			for i, v := range x {
				if want := float32(0); i == hot && math.Abs(float64(v)-1) > 1e-6 || i != hot && v != want {
					t.Fatalf("n=%d hot=%d: x[%d] = %g", n, hot, i, v)
				}
			}
		}
		x := make([]float32, n)
		want := make([]float64, n)
		for i := range x {
			x[i] = []float32{math.MaxFloat32, -math.MaxFloat32, 0}[i%3]
			if i%3 == 0 {
				want[i] = 1 / float64((n+2)/3)
			}
		}
		SoftmaxInPlace(x)
		check(t, fmt.Sprintf("huge values n=%d", n), x, want, 1e-6)
	}
}

// A NaN must reach the output instead of turning into a plausible weight.
func TestSoftmaxPropagatesNaN(t *testing.T) {
	nan, negInf := float32(math.NaN()), float32(math.Inf(-1))
	allNaN := func(name string, x []float32) {
		t.Helper()
		if i := slices.IndexFunc(x, func(v float32) bool { return v == v }); i >= 0 {
			t.Errorf("%s: got %g at %d, want only NaN", name, x[i], i)
		}
	}
	rng := rand.New(rand.NewPCG(15, 16))
	const headDim = 5
	for n := 1; n <= 40; n++ {
		x := slices.Repeat([]float32{negInf}, n)
		SoftmaxInPlace(x)
		allNaN(fmt.Sprintf("SoftmaxInPlace n=%d of -Inf", n), x)
		for bad := range n {
			x := randVec(rng, n, 1)
			x[bad] = nan
			SoftmaxInPlace(x)
			allNaN(fmt.Sprintf("SoftmaxInPlace n=%d NaN at %d", n, bad), x)

			q, k, v := randVec(rng, headDim, 1), randVec(rng, headDim*n, 1), randVec(rng, headDim*n, 1)
			k[bad*headDim+bad%headDim] = nan
			out := make([]float32, headDim)
			CausalAttnHead(q, k, v, out, make([]float32, n), 0, n, headDim, 0.5)
			allNaN(fmt.Sprintf("CausalAttnHead n=%d NaN in key %d", n, bad), out)
		}
	}
}

func TestRoPE(t *testing.T) {
	const theta = 1e6
	rng := rand.New(rand.NewPCG(3, 4))
	for _, headDim := range []int{2, 6, 64} {
		for _, pos := range []int{0, 1, 7, 2047} {
			x := randVec(rng, 3*headDim, 1)
			half, inter := slices.Clone(x), slices.Clone(x)
			wantHalf, wantInter := make([]float64, len(x)), make([]float64, len(x))
			for h := 0; h < len(x); h += headDim {
				for i := range headDim / 2 {
					sin, cos := math.Sincos(float64(pos) * math.Pow(theta, -2*float64(i)/float64(headDim)))
					rotate := func(dst []float64, ia, ib int) {
						a, b := float64(x[ia]), float64(x[ib])
						dst[ia], dst[ib] = a*cos-b*sin, b*cos+a*sin
					}
					rotate(wantHalf, h+i, h+i+headDim/2)
					rotate(wantInter, h+2*i, h+2*i+1)
				}
			}
			ApplyRoPEHalfSplit(half, headDim, pos, theta)
			ApplyRoPEInterleaved(inter, headDim, pos, theta)
			check(t, fmt.Sprintf("half split headDim=%d pos=%d", headDim, pos), half, wantHalf, 1e-6)
			check(t, fmt.Sprintf("interleaved headDim=%d pos=%d", headDim, pos), inter, wantInter, 1e-6)
		}
	}
}

// Audio must not depend on the machine's CPU count, so results are compared bit
// by bit.
func TestThreadCountDoesNotChangeResults(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	q8, f32 := randQ8(rng, 1027, 768), randF32(rng, 1027, 257)
	long := randQ8(rng, 1027, 3072) // the kernel splits rows of this length
	xq, xf, xl := randVec(rng, 5*768, 1), randVec(rng, 5*257, 1), randVec(rng, 5*3072, 1)
	run := func(p *Pool) []float32 {
		y := make([]float32, 17*1027)
		MatVecQ8F32(p, q8, xq[:768], y[:1027])
		MatVecF32(p, f32, xf[:257], y[1027:2*1027])
		MatMulF32Transpose(p, xf, 5, f32, y[2*1027:7*1027])
		MatMulQ8F32Transpose(p, xq, 5, q8, y[7*1027:12*1027])
		MatMulQ8F32Transpose(p, xl, 5, long, y[12*1027:])
		return y
	}
	want := run(nil)
	for threads := 1; threads <= 9; threads++ {
		if !slices.Equal(run(newTestPool(t, threads)), want) {
			t.Errorf("%d threads give another result than none", threads)
		}
	}
}

func TestHotKernelsZeroAllocs(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 8))
	q8, f32 := randQ8(rng, 768, 768), randF32(rng, 1024, 256)
	x, y := randVec(rng, 768, 1), make([]float32, 8*1024)
	xm, xq := randVec(rng, 8*256, 1), randVec(rng, 5*768, 1)
	kv, scores := randVec(rng, 100*64, 1), make([]float32, 100)
	noop := func(int, int) {}
	for _, p := range []*Pool{nil, newTestPool(t, 1), newTestPool(t, 4)} {
		for name, fn := range map[string]func(){
			"MatVecQ8F32":          func() { MatVecQ8F32(p, q8, x, y[:768]) },
			"MatVecF32":            func() { MatVecF32(p, f32, x[:256], y[:1024]) },
			"MatMulF32Transpose":   func() { MatMulF32Transpose(p, xm, 8, f32, y) },
			"MatMulQ8F32Transpose": func() { MatMulQ8F32Transpose(p, xq, 5, q8, y[:5*768]) },
			"Run":                  func() { p.Run(noop) },
			"Dot":                  func() { y[0] = Dot(x, x) },
			"Axpy":                 func() { Axpy(y[:768], x, 0.1) },
			"RMSNorm":              func() { RMSNorm(y[:768], x, x, 1e-6) },
			"LayerNorm":            func() { LayerNorm(y[:768], x, x, x, 1e-5) },
			"SoftmaxInPlace":       func() { SoftmaxInPlace(y[:101]) },
			"SiLUMulInPlace":       func() { SiLUMulInPlace(y[:101], x[:101]) },
			"GELUInPlace":          func() { GELUInPlace(y[:101]) },
			"ReLUInPlace":          func() { ReLUInPlace(y[:101]) },
			"RoPE":                 func() { ApplyRoPEHalfSplit(y[:768], 64, 9, 1e6) },
			"CausalAttnHead":       func() { CausalAttnHead(x[:64], kv, kv, y[:64], scores, 0, 100, 64, 0.125) },
		} {
			if n := testing.AllocsPerRun(10, fn); n != 0 {
				t.Errorf("%s with %d threads: %v allocs per run, want 0", name, p.Threads(), n)
			}
		}
	}
}

func TestPoolRaceAndClose(t *testing.T) {
	before := runtime.NumGoroutine()
	p := NewPool(8)
	if p.Threads() != 8 {
		t.Fatalf("Threads() = %d, want 8", p.Threads())
	}
	const callers, runs, rows = 20, 10, 1003
	var wg sync.WaitGroup
	for range callers {
		wg.Go(func() {
			for range runs {
				// Not atomic: the race detector checks that Run orders these writes.
				seen := make([]int, rows)
				workers := make([]int, 8)
				p.Run(func(id, n int) {
					workers[id] += n
					for r := id * rows / n; r < (id+1)*rows/n; r++ {
						seen[r]++
					}
				})
				if i := slices.IndexFunc(seen, func(n int) bool { return n != 1 }); i >= 0 {
					t.Errorf("row %d ran %d times", i, seen[i])
				}
				if !slices.Equal(workers, slices.Repeat([]int{8}, 8)) {
					t.Errorf("workers got numWorkers %v, want 8 once each", workers)
				}
			}
		})
	}
	wg.Wait()
	time.Sleep(20 * time.Millisecond) // long enough for the workers to park
	var ran atomic.Int32
	p.Run(func(int, int) { ran.Add(1) })
	if ran.Load() != 8 {
		t.Errorf("%d workers ran after an idle period, want 8", ran.Load())
	}

	for range 4 { // idempotent, concurrently too
		wg.Go(p.Close)
	}
	wg.Wait()
	p.Close()
	for i := 0; runtime.NumGoroutine() > before; i++ {
		if i == 200 {
			t.Fatalf("%d goroutines after Close, %d before NewPool", runtime.NumGoroutine(), before)
		}
		time.Sleep(5 * time.Millisecond)
	}
	mustPanic(t, "closed", func() { p.Run(func(int, int) {}) })
}

func TestPoolConcurrentKernels(t *testing.T) {
	rng := rand.New(rand.NewPCG(9, 10))
	p := newTestPool(t, 4)
	var wg sync.WaitGroup
	for range 6 {
		w, x := randQ8(rng, 512, 256), randVec(rng, 256, 1)
		want := refMatVecQ8(w, x)
		wg.Go(func() {
			y := make([]float32, 512)
			for range 50 {
				MatVecQ8F32(p, w, x, y)
			}
			check(t, "shared pool", y, want, linearTol)
		})
	}
	wg.Wait()
}

func TestPoolMoreWorkersThanCPUs(t *testing.T) {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(1))
	p := newTestPool(t, 16)
	var n atomic.Int32
	start := time.Now()
	for range 200 {
		p.Run(func(int, int) { n.Add(1) })
	}
	if n.Load() != 200*16 {
		t.Errorf("%d calls, want %d", n.Load(), 200*16)
	}
	if d := time.Since(start); d > 5*time.Second {
		t.Errorf("200 runs on one CPU took %v", d)
	}
}

func TestPoolDefaults(t *testing.T) {
	for _, threads := range []int{0, -3} {
		if n := newTestPool(t, threads).Threads(); n < 1 || n > runtime.GOMAXPROCS(0) {
			t.Errorf("NewPool(%d) has %d threads", threads, n)
		}
	}
	var p *Pool
	calls := 0
	p.Run(func(id, n int) {
		if calls++; id != 0 || n != 1 {
			t.Errorf("nil pool ran fn(%d, %d)", id, n)
		}
	})
	if calls != 1 || p.Threads() != 1 {
		t.Errorf("nil pool made %d calls and has %d threads", calls, p.Threads())
	}
	p.Close()
}

// A panic on the caller's share must not leave the pool locked.
func TestPoolSurvivesCallerPanic(t *testing.T) {
	p := newTestPool(t, 4)
	mustPanic(t, "boom", func() {
		p.Run(func(id, _ int) {
			if id == 0 {
				panic("boom")
			}
		})
	})
	var n atomic.Int32
	p.Run(func(int, int) { n.Add(1) })
	if n.Load() != 4 {
		t.Errorf("%d workers ran after a panic, want 4", n.Load())
	}
}

func TestPoolRejectsNilFunc(t *testing.T) {
	for _, threads := range []int{0, 1, 4} { // 0 is the nil pool
		var p *Pool
		if threads > 0 {
			p = NewPool(threads) // not newTestPool, whose Close would hang too
		}
		done := make(chan struct{})
		go func() {
			defer close(done)
			mustPanic(t, "kernels: Run of a nil function", func() { p.Run(nil) })
			var n atomic.Int32
			p.Run(func(int, int) { n.Add(1) })
			if int(n.Load()) != p.Threads() {
				t.Errorf("%d workers ran after Run(nil), want %d", n.Load(), p.Threads())
			}
			p.Close()
		}()
		select {
		case <-done:
		case <-time.After(10 * time.Second):
			t.Fatalf("threads=%d: Run(nil) or what follows it hangs", threads)
		}
	}
}

func mustPanic(t *testing.T, substr string, fn func()) {
	t.Helper()
	defer func() {
		t.Helper()
		if r := recover(); r == nil || !strings.Contains(fmt.Sprint(r), substr) {
			t.Errorf("got panic %v, want one with %q", r, substr)
		}
	}()
	fn()
}

func TestShapeMismatchPanics(t *testing.T) {
	v := func(n int) []float32 { return make([]float32, n) }
	rng := rand.New(rand.NewPCG(11, 12))
	q8, f32 := randQ8(rng, 4, 64), randF32(rng, 4, 8)
	for name, fn := range map[string]func(){
		"MatVecQ8F32":            func() { MatVecQ8F32(nil, q8, v(63), v(4)) },
		"MatVecQ8F32 ":           func() { MatVecQ8F32(nil, q8, v(64), v(5)) },
		"MatVecF32":              func() { MatVecF32(nil, f32, v(9), v(4)) },
		"MatMulF32Transpose":     func() { MatMulF32Transpose(nil, v(16), 2, f32, v(4)) },
		"MatMulQ8F32Transpose":   func() { MatMulQ8F32Transpose(nil, v(128), 2, q8, v(4)) },
		"MatMulQ8F32Transpose ":  func() { MatMulQ8F32Transpose(nil, v(64), 2, q8, v(8)) },
		"MatMulQ8F32Transpose  ": func() { MatMulQ8F32Transpose(nil, nil, -1, q8, nil) },
		"Dot":                    func() { Dot(v(3), v(4)) },
		"Axpy":                   func() { Axpy(v(3), v(4), 1) },
		"RMSNorm":                func() { RMSNorm(v(3), v(3), v(4), 0) },
		"LayerNorm":              func() { LayerNorm(v(3), v(3), v(3), v(2), 0) },
		"SiLUMulInPlace":         func() { SiLUMulInPlace(v(3), v(2)) },
		"ApplyRoPEHalfSplit":     func() { ApplyRoPEHalfSplit(v(9), 3, 1, 1e4) },
		"ApplyRoPEInterleaved":   func() { ApplyRoPEInterleaved(v(9), 4, 1, 1e4) },
		"CausalAttnHead":         func() { CausalAttnHead(v(4), v(8), v(8), v(4), v(3), 0, 3, 4, 1) },
		"CausalAttnHead ":        func() { CausalAttnHead(v(4), v(8), v(8), v(4), v(1), 0, 2, 4, 1) },
		"Conv1D":                 func() { Conv1D(nil, v(5), 1, 5, v(3), nil, 1, 3, 1, 0, 1, 1, v(4)) },
		"Conv1D ":                func() { Conv1D(nil, v(9), 3, 3, v(3), nil, 2, 1, 1, 0, 1, 2, v(6)) },
		"Conv2D":                 func() { Conv2D(nil, v(4), 1, 2, 2, v(9), nil, 1, 3, 3, 1, 1, 0, 0, nil) },
		"AvgPool1D":              func() { AvgPool1D(v(8), 2, 4, 3, v(5)) },
		"AvgPool1D ":             func() { AvgPool1D(v(7), 2, 4, 2, v(4)) },
		"AvgPool1D  ":            func() { AvgPool1D(v(8), 2, 4, 0, v(4)) },
		"BatchNorm1D":            func() { BatchNorm1D(v(4), 2, 2, v(2), v(2), v(2), v(3), 0) },
		"BatchNorm2D":            func() { BatchNorm2D(v(7), 2, 2, 2, v(2), v(2), v(2), v(2), 0) },
	} {
		mustPanic(t, "kernels: "+strings.TrimSpace(name), fn)
	}
}

func TestConvAndBatchNorm(t *testing.T) {
	near := func(name string, got, want []float32) {
		t.Helper()
		check(t, name, got, wide(want), 1e-5)
	}
	// Two channels, T=5, kernel 3 with dilation 2 and pad 2: y[t] = w0*x[t-2] + w1*x[t] + w2*x[t+2].
	in := []float32{1, 2, 3, 4, 5, 10, 20, 30, 40, 50}
	out := make([]float32, 5)
	Conv1D(nil, in, 2, 5, []float32{1, 2, 3, 1, 0, -1}, []float32{0.5}, 1, 3, 1, 2, 2, 1, out)
	near("Conv1D groups=1", out, []float32{
		2*1 + 3*3 + 0.5 - 30,
		2*2 + 3*4 + 0.5 - 40,
		1 + 2*3 + 3*5 + 0.5 + 10 - 50,
		2 + 2*4 + 0.5 + 20,
		3 + 2*5 + 0.5 + 30,
	})
	out = make([]float32, 10)
	Conv1D(nil, in, 2, 5, []float32{1, 2, 3, 1, 0, -1}, nil, 2, 3, 1, 2, 2, 2, out)
	near("Conv1D groups=2", out, []float32{11, 16, 22, 10, 13, -30, -40, 10 - 50, 20, 30})
	out = make([]float32, 3)
	Conv1D(nil, in[:5], 1, 5, []float32{1, 10}, nil, 1, 2, 2, 1, 1, 1, out)
	near("Conv1D stride=2", out, []float32{10, 32, 54})

	// 1x3x4 input 1..12, 3x3 kernel of ones, stride 2, pad 1: sums over the
	// parts of the windows centred on rows 0 and 2, columns 0 and 2.
	img := []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}
	ones := slices.Repeat([]float32{1}, 9)
	out = make([]float32, 4)
	Conv2D(nil, img, 1, 3, 4, ones, []float32{100}, 1, 3, 3, 2, 2, 1, 1, out)
	near("Conv2D stride=2", out, []float32{114, 130, 130, 154})
	// The same with a kernel that is not symmetric, and stride 2x1 as in CAM++.
	kernel := []float32{1, 2, 3, 4, 5, 6, 7, 8, 9}
	out = make([]float32, 8)
	Conv2D(nil, img, 1, 3, 4, kernel, nil, 1, 3, 3, 2, 1, 1, 1, out)
	near("Conv2D stride=2x1", out, []float32{
		5*1 + 6*2 + 8*5 + 9*6, 4*1 + 5*2 + 6*3 + 7*5 + 8*6 + 9*7, 4*2 + 5*3 + 6*4 + 7*6 + 8*7 + 9*8, 4*3 + 5*4 + 7*7 + 8*8,
		2*5 + 3*6 + 5*9 + 6*10, 1*5 + 2*6 + 3*7 + 4*9 + 5*10 + 6*11, 1*6 + 2*7 + 3*8 + 4*10 + 5*11 + 6*12, 1*7 + 2*8 + 4*11 + 5*12,
	})
	// Two input and two output channels with a 1x1 kernel: a matrix product.
	out = make([]float32, 4)
	Conv2D(nil, []float32{1, 2, 3, 4}, 2, 1, 2, []float32{1, 10, 2, 20}, []float32{0, 1}, 2, 1, 1, 1, 1, 0, 0, out)
	near("Conv2D 1x1", out, []float32{31, 42, 63, 85})

	x := []float32{1, 2, 3, 10, 20, 30}
	BatchNorm1D(x, 2, 3, []float32{2, 3}, []float32{1, -1}, []float32{2, 20}, []float32{3, 24}, 1)
	near("BatchNorm1D", x, []float32{0, 1, 2, -7, -1, 5})
	x = []float32{1, 2, 3, 4, 5, 6, 7, 8}
	BatchNorm2D(x, 2, 2, 2, []float32{1, 2}, []float32{0, 5}, []float32{1, 6}, []float32{4, 1}, 0)
	near("BatchNorm2D", x, []float32{0, 0.5, 1, 1.5, 3, 5, 7, 9})
}

// TestConvMatchesReference covers outputs around the length of a strip, edges
// wider than the input and every option together.
func TestConvMatchesReference(t *testing.T) {
	rng, pool := rand.New(rand.NewPCG(21, 22)), newTestPool(t, 3)
	for _, n := range []int{1, 2, 7, 63, 64, 65, 200} {
		for _, c := range []struct{ size, stride, pad, dilation, groups int }{
			{1, 1, 0, 1, 1}, {3, 1, 1, 1, 1}, {3, 1, 2, 2, 1}, {5, 2, 2, 1, 1}, {5, 3, 4, 2, 2}, {2, 1, 3, 3, 3}, {3, 1, 200, 1, 1},
		} {
			inC, outC := 2*c.groups, 3*c.groups
			if n+2*c.pad <= c.dilation*(c.size-1) {
				continue
			}
			outT := (n+2*c.pad-c.dilation*(c.size-1)-1)/c.stride + 1
			in, w, bias := randVec(rng, inC*n, 1), randVec(rng, outC*2*c.size, 1), randVec(rng, outC, 1)
			want := make([]float64, outC*outT)
			for o := range outC {
				for u := range outT {
					sum := float64(bias[o])
					for i := range 2 {
						for k := range c.size {
							if at := u*c.stride + k*c.dilation - c.pad; at >= 0 && at < n {
								sum += float64(in[(o/3*2+i)*n+at]) * float64(w[(o*2+i)*c.size+k])
							}
						}
					}
					want[o*outT+u] = sum
				}
			}
			got := make([]float32, outC*outT)
			Conv1D(pool, in, inC, n, w, bias, outC, c.size, c.stride, c.pad, c.dilation, c.groups, got)
			check(t, fmt.Sprintf("Conv1D n=%d %+v", n, c), got, want, 1e-5)
		}

		const inC, outC, inH, kH, kW = 2, 3, 5, 3, 2
		for _, s := range [][4]int{{1, 1, 1, 1}, {2, 1, 1, 1}, {2, 2, 0, 1}, {1, 3, 2, 4}} {
			sH, sW, pH, pW := s[0], s[1], s[2], s[3]
			outH, outW := (inH+2*pH-kH)/sH+1, (n+2*pW-kW)/sW+1
			in, w := randVec(rng, inC*inH*n, 1), randVec(rng, outC*inC*kH*kW, 1)
			want := make([]float64, outC*outH*outW)
			for j := range want {
				o, y, x := j/(outH*outW), j/outW%outH, j%outW
				for k := range inC * kH * kW {
					i, row, col := k/(kH*kW), y*sH+k/kW%kH-pH, x*sW+k%kW-pW
					if row >= 0 && row < inH && col >= 0 && col < n {
						want[j] += float64(in[(i*inH+row)*n+col]) * float64(w[o*inC*kH*kW+k])
					}
				}
			}
			got := make([]float32, outC*outH*outW)
			Conv2D(pool, in, inC, inH, n, w, nil, outC, kH, kW, sH, sW, pH, pW, got)
			check(t, fmt.Sprintf("Conv2D n=%d %v", n, s), got, want, 1e-5)
		}
	}
}

func TestAvgPool1D(t *testing.T) {
	x := []float32{1, 2, 3, 4, 5, 10, 20, 30, 40, -50} // two channels, T=5
	for _, c := range []struct {
		name   string
		x      []float32
		T, seg int
		want   []float32
	}{
		{"partial last segment", x, 5, 2, []float32{1.5, 3.5, 5, 15, 35, -50}},
		{"exact multiple", []float32{1, 2, 3, 4, 5, 6, 0, -1, 1, 2, 2, 8}, 6, 3, []float32{2, 5, 0, 4}},
		{"longer than the input", x, 5, 100, []float32{3, 10}},
		{"as long as the input", x, 5, 5, []float32{3, 10}},
		{"single values", x, 5, 1, x},
		{"no frames", nil, 0, 3, nil},
		// In float32, adding these up one by one loses the 1.
		{"cancelling values", []float32{1e8, 1, -1e8, 3, 0, 0}, 3, 3, []float32{1. / 3, 1}},
	} {
		got := make([]float32, len(c.want))
		AvgPool1D(c.x, 2, c.T, c.seg, got)
		if !slices.Equal(got, c.want) {
			t.Errorf("%s: got %v, want %v", c.name, got, c.want)
		}
	}
}

func benchPools(b *testing.B, fn func(b *testing.B, p *Pool)) {
	for _, threads := range []int{1, 4} {
		b.Run(fmt.Sprintf("threads=%d", threads), func(b *testing.B) {
			p := newTestPool(b, threads)
			b.ReportAllocs()
			fn(b, p)
		})
	}
}

func BenchmarkMatVecQ8F32(b *testing.B) {
	rng := rand.New(rand.NewPCG(1, 1))
	for _, d := range [][2]int{{3072, 768}, {768, 3072}, {768, 768}} {
		w, x, y := randQ8(rng, d[0], d[1]), randVec(rng, d[1], 1), make([]float32, d[0])
		b.Run(fmt.Sprintf("%dx%d", d[0], d[1]), func(b *testing.B) {
			benchPools(b, func(b *testing.B, p *Pool) {
				b.SetBytes(int64(len(w.Qs)*32 + len(w.Scales)*4))
				for b.Loop() {
					MatVecQ8F32(p, w, x, y)
				}
			})
		})
	}
}

// Each case does the same product: as a batch, token by token, and with the
// weights as float32, whose speed is the target.
func BenchmarkMatMulQ8F32Transpose(b *testing.B) {
	rng := rand.New(rand.NewPCG(1, 1))
	const m = 64
	for _, d := range [][2]int{{3072, 768}, {768, 3072}, {768, 768}} {
		rows, cols := d[0], d[1]
		w, f32 := randQ8(rng, rows, cols), randF32(rng, rows, cols)
		x, y := randVec(rng, m*cols, 1), make([]float32, m*rows)
		for _, c := range []struct {
			name string
			fn   func(p *Pool)
		}{
			{"batched", func(p *Pool) { MatMulQ8F32Transpose(p, x, m, w, y) }},
			{"MatVecQ8F32", func(p *Pool) {
				for i := range m {
					MatVecQ8F32(p, w, x[i*cols:][:cols], y[i*rows:][:rows])
				}
			}},
			{"MatMulF32Transpose", func(p *Pool) { MatMulF32Transpose(p, x, m, f32, y) }},
		} {
			b.Run(fmt.Sprintf("%dx%d/%s", rows, cols, c.name), func(b *testing.B) {
				benchPools(b, func(b *testing.B, p *Pool) {
					for b.Loop() {
						c.fn(p)
					}
					b.ReportMetric(float64(b.N*m*rows*cols)/1e9/b.Elapsed().Seconds(), "GMAC/s")
				})
			})
		}
	}
}

func BenchmarkMatVecF32(b *testing.B) {
	rng := rand.New(rand.NewPCG(1, 1))
	w, x, y := randF32(rng, 1024, 768), randVec(rng, 768, 1), make([]float32, 1024)
	benchPools(b, func(b *testing.B, p *Pool) {
		b.SetBytes(int64(len(w.Data) * 4))
		for b.Loop() {
			MatVecF32(p, w, x, y)
		}
	})
}

func BenchmarkMatMulF32Transpose(b *testing.B) {
	rng := rand.New(rand.NewPCG(1, 1))
	w, x, y := randF32(rng, 1024, 256), randVec(rng, 64*256, 1), make([]float32, 64*1024)
	benchPools(b, func(b *testing.B, p *Pool) {
		b.SetBytes(int64(len(w.Data) * 4 * 64))
		for b.Loop() {
			MatMulF32Transpose(p, x, 64, w, y)
		}
	})
}

func BenchmarkCausalAttnHead(b *testing.B) {
	rng := rand.New(rand.NewPCG(1, 1))
	q, kv, out, scores := randVec(rng, 64, 1), randVec(rng, 500*64, 1), make([]float32, 64), make([]float32, 500)
	b.SetBytes(int64(2 * len(kv) * 4))
	b.ReportAllocs()
	for b.Loop() {
		CausalAttnHead(q, kv, kv, out, scores, 0, 500, 64, 0.125)
	}
}

func BenchmarkVector(b *testing.B) {
	rng := rand.New(rand.NewPCG(1, 1))
	const n = 768
	x, w, y := randVec(rng, n, 1), randVec(rng, n, 1), make([]float32, n)
	for _, c := range []struct {
		name string
		fn   func()
	}{
		{"Dot", func() { y[0] = Dot(x, w) }},
		{"Axpy", func() { Axpy(y, x, 1e-9) }},
		{"Softmax", func() { copy(y, x); SoftmaxInPlace(y) }},
		{"GELU", func() { copy(y, x); GELUInPlace(y) }},
		{"SiLUMul", func() { copy(y, x); SiLUMulInPlace(y, w) }},
		{"RMSNorm", func() { RMSNorm(y, x, w, 1e-6) }},
		{"LayerNorm", func() { LayerNorm(y, x, w, w, 1e-5) }},
		{"RoPEHalfSplit", func() { ApplyRoPEHalfSplit(y, 64, 100, 1e6) }},
	} {
		b.Run(c.name, func(b *testing.B) {
			b.SetBytes(n * 4)
			b.ReportAllocs()
			for b.Loop() {
				c.fn()
			}
		})
	}
}

func BenchmarkPoolRun(b *testing.B) {
	benchPools(b, func(b *testing.B, p *Pool) {
		fn := func(int, int) {}
		for b.Loop() {
			p.Run(fn)
		}
	})
}
