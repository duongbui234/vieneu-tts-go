// Package kernels has the compute kernels of the models in pure Go, for AVX2
// and NEON through simd/archsimd and as a portable fallback, and the worker
// pool that runs them.
//
// Slices of the wrong length are programming errors and cause a panic.
package kernels

import (
	"fmt"
	"math"
	"unsafe"

	"github.com/duongbui234/vieneu-tts-go/internal/gguf"
)

// The algorithms in this file are written once, in terms of what each backend
// defines: vec, a vector of width float32 values (one value in the scalar
// backend), and
//
//	loadVec, loadPart, storePart, splat  move values; the Part functions take
//	                                     up to width values, zeros filling the rest
//	hsum, hmax, sum4                     reduce vectors
//	pow2                                 computes 2^n for integral n in [-127, 127],
//	                                     with 0 for -127
//	keepNaN                              replaces what fastExp returned by NaN
//	                                     where its argument is NaN
//	q8Dot2                               multiplies two Q8_0 rows by a vector
//	dequantize                           converts Q8_0 blocks to float32
//	endVec                               ends vector code before scalar float
//	                                     code, on every path
//
// Loops must not do scalar float32 arithmetic between vector operations, which
// makes some CPUs stall.

const (
	// minParallelWork is the number of multiply-adds from which a kernel uses the
	// pool: about 5 µs of work for one core, where a dispatch takes 0.5 to 1 µs.
	minParallelWork = 1 << 16
	// rowGroup is the number of rows that the matrix kernels compute at a time.
	// Splitting work at its multiples keeps results independent of the split.
	rowGroup = 4
	maxWidth = 8
)

// SIMDEnabled reports whether this build uses vector instructions.
func SIMDEnabled() bool { return width > 1 }

// KernelBackend returns the name of the kernels in this build.
func KernelBackend() string { return backend }

// The innermost loops walk pointers instead of indexing slices, after checking
// the lengths once: Go 1.27 computes the address of each vector in a slice
// separately, which makes these loops 15 to 25% slower. A pointer must not
// be moved past the end of its slice, so each step but the first moves it.

func start(s []float32) unsafe.Pointer { return unsafe.Pointer(unsafe.SliceData(s)) }

// skip returns p moved by n vectors.
func skip(p unsafe.Pointer, n int) unsafe.Pointer { return unsafe.Add(p, n*width*4) }

// vecAt loads the i-th vector after p, which needs no alignment.
func vecAt(p unsafe.Pointer, i int) vec { return *(*vec)(skip(p, i)) }

func badShape(kernel string, dims ...int) {
	panic(fmt.Sprintf("kernels: %s: shapes and slice lengths %v do not match", kernel, dims))
}

// MatVecQ8F32 computes y = w * x. y must not overlap x.
func MatVecQ8F32(p *Pool, w *gguf.Q8Matrix, x, y []float32) {
	n := w.Rows * w.Blocks
	if w.Cols != 32*w.Blocks || len(w.Scales) != n || len(w.Qs) != n || len(x) != w.Cols || len(y) != w.Rows {
		badShape("MatVecQ8F32", w.Rows, w.Cols, len(w.Scales), len(w.Qs), len(x), len(y))
	}
	if !p.worthwhile(w.Rows * w.Cols) {
		q8Rows(w, x, y, 0, w.Rows)
		return
	}
	p.runRowJob(rowJob{
		run: func(j *rowJob, lo, hi int) { q8Rows(j.q8, j.x, j.y, lo, hi) },
		n:   w.Rows, q8: w, x: x, y: y,
	})
}

func q8Rows(w *gguf.Q8Matrix, x, y []float32, lo, hi int) {
	n := w.Blocks
	for r := lo; r < hi; r += 2 {
		s := min(r+1, hi-1) // the last row of an odd number is computed twice
		y[r], y[s] = q8Dot2(w.Qs[r*n:][:n], w.Qs[s*n:][:n], w.Scales[r*n:][:n], w.Scales[s*n:][:n], x)
	}
}

// MatMulQ8F32Transpose computes y[M,Rows] = x[M,Cols] * w^T. y must not overlap x.
func MatMulQ8F32Transpose(p *Pool, x []float32, M int, w *gguf.Q8Matrix, y []float32) {
	n := w.Rows * w.Blocks
	if M < 0 || w.Cols != 32*w.Blocks || len(w.Scales) != n || len(w.Qs) != n || len(x) != M*w.Cols || len(y) != M*w.Rows {
		badShape("MatMulQ8F32Transpose", M, w.Rows, w.Cols, len(w.Scales), len(w.Qs), len(x), len(y))
	}
	switch {
	case M == 0:
		return
	case M == 1:
		MatVecQ8F32(p, w, x, y)
		return
	case w.Cols == 0: // q8MulRows would leave y as it is
		clear(y)
		return
	}
	if !p.worthwhile(M * w.Rows * w.Cols) {
		q8MulRows(x, M, w, y, 0, w.Rows)
		return
	}
	p.runRowJob(rowJob{
		run: func(j *rowJob, lo, hi int) { q8MulRows(j.x, j.m, j.q8, j.y, lo, hi) },
		n:   w.Rows, q8: w, x: x, y: y, m: M,
	})
}

// q8MulRows computes the columns [lo, hi) of y = x * w^T for m rows of x, lo and
// hi being as for mulRows. Converting the weights to float32 takes longer than
// multiplying by them, so it converts a strip of rowGroup rows once, for all
// rows of x.
func q8MulRows(x []float32, m int, w *gguf.Q8Matrix, y []float32, lo, hi int) {
	// Longer rows are done in parts. A strip then stays in the L1 cache, with 24
	// KB for AVX2, and rounding errors stay small even without vectors.
	const maxLen = 192 * width
	var buf [rowGroup*maxLen + 16]float32
	// Aligned to 64 bytes, as loads that straddle cache lines cost about 10%.
	strip := buf[-uintptr(start(buf[:]))/4%16:]
	var sums [2][rowGroup]float32
	n, k := w.Rows, w.Cols
	for c := lo; c < hi; c += rowGroup {
		rows := min(rowGroup, n-c)
		for from := 0; from < k; from += maxLen {
			size := min(maxLen, k-from)
			for i := range rows {
				b := (c+i)*w.Blocks + from/32
				dequantize(w.Qs[b:][:size/32], w.Scales[b:][:size/32], strip[i*size:][:size])
			}
			row := func(i int) []float32 { return strip[min(i, rows-1)*size:][:size] }
			w0, w1, w2, w3 := row(0), row(1), row(2), row(3)
			for i := 0; i < m; i += 2 {
				pair := min(2, m-i) // the last row of an odd number is computed twice
				dot2x4(x[i*k+from:][:size], x[(i+pair-1)*k+from:][:size], w0, w1, w2, w3, &sums[0], &sums[1])
				for t := range pair {
					dst := y[(i+t)*n+c:][:rows]
					if from == 0 {
						copy(dst, sums[t][:])
					} else {
						Axpy(dst, sums[t][:rows], 1)
					}
				}
			}
		}
	}
	endVec()
}

// MatVecF32 computes y = w * x. y must not overlap x.
func MatVecF32(p *Pool, w *gguf.F32Matrix, x, y []float32) {
	if len(w.Data) != w.Rows*w.Cols || len(x) != w.Cols || len(y) != w.Rows {
		badShape("MatVecF32", w.Rows, w.Cols, len(w.Data), len(x), len(y))
	}
	mulTranspose(p, x, 1, w, y)
}

// MatMulF32Transpose computes y[M,N] = x[M,K] * w[N,K]^T. y must not overlap x.
func MatMulF32Transpose(p *Pool, x []float32, M int, w *gguf.F32Matrix, y []float32) {
	if M < 0 || len(w.Data) != w.Rows*w.Cols || len(x) != M*w.Cols || len(y) != M*w.Rows {
		badShape("MatMulF32Transpose", M, w.Rows, w.Cols, len(w.Data), len(x), len(y))
	}
	mulTranspose(p, x, M, w, y)
}

func mulTranspose(p *Pool, x []float32, m int, w *gguf.F32Matrix, y []float32) {
	if !p.worthwhile(m * len(w.Data)) {
		mulRows(x, m, w.Data, w.Cols, w.Rows, y, 0, w.Rows)
		return
	}
	p.runRowJob(rowJob{
		run: func(j *rowJob, lo, hi int) {
			mulRows(j.x, j.m, j.f32.Data, j.f32.Cols, j.f32.Rows, j.y, lo, hi)
		},
		n: w.Rows, f32: w, x: x, y: y, m: m,
	})
}

// mulRows computes the columns [lo, hi) of y[m,n] = x[m,k] * w[n,k]^T, lo being
// a multiple of rowGroup and hi too unless it is n.
func mulRows(x []float32, m int, w []float32, k, n int, y []float32, lo, hi int) {
	var spare [2][rowGroup]float32
	for c := lo; c < hi; c += rowGroup {
		row := func(i int) []float32 { return w[min(c+i, n-1)*k:][:k] }
		w0, w1, w2, w3 := row(0), row(1), row(2), row(3)
		// The last group can have fewer rows, and then goes through spare.
		full := c+rowGroup <= n
		out := func(i int) *[rowGroup]float32 {
			if full {
				return (*[rowGroup]float32)(y[i*n+c:])
			}
			return &spare[i%2]
		}
		i := 0
		for ; i+2 <= m; i += 2 {
			dot2x4(x[i*k:][:k], x[(i+1)*k:][:k], w0, w1, w2, w3, out(i), out(i+1))
			if !full {
				copy(y[i*n+c:][:n-c], spare[0][:])
				copy(y[(i+1)*n+c:][:n-c], spare[1][:])
			}
		}
		if i < m {
			dot1x4(x[i*k:][:k], w0, w1, w2, w3, out(i))
			if !full {
				copy(y[i*n+c:][:n-c], spare[i%2][:])
			}
		}
	}
	endVec()
}

// dot2x4 computes the products of two rows of x with four rows of w. Eight sums
// are enough to keep both multiply-add units of an x64 core busy.
func dot2x4(x0, x1, w0, w1, w2, w3 []float32, y0, y1 *[4]float32) {
	n := len(x0)
	x1, w0, w1, w2, w3 = x1[:n], w0[:n], w1[:n], w2[:n], w3[:n]
	var a0, a1, a2, a3, b0, b1, b2, b3 vec
	p, q := start(x0), start(x1)
	r0, r1, r2, r3 := start(w0), start(w1), start(w2), start(w3)
	for i := range n / (2 * width) {
		if i > 0 {
			p, q = skip(p, 2), skip(q, 2)
			r0, r1, r2, r3 = skip(r0, 2), skip(r1, 2), skip(r2, 2), skip(r3, 2)
		}
		u, v := vecAt(p, 0), vecAt(q, 0)
		a0, b0 = mulAdd2(vecAt(r0, 0), u, v, a0, b0)
		a1, b1 = mulAdd2(vecAt(r1, 0), u, v, a1, b1)
		a2, b2 = mulAdd2(vecAt(r2, 0), u, v, a2, b2)
		a3, b3 = mulAdd2(vecAt(r3, 0), u, v, a3, b3)
		u, v = vecAt(p, 1), vecAt(q, 1)
		a0, b0 = mulAdd2(vecAt(r0, 1), u, v, a0, b0)
		a1, b1 = mulAdd2(vecAt(r1, 1), u, v, a1, b1)
		a2, b2 = mulAdd2(vecAt(r2, 1), u, v, a2, b2)
		a3, b3 = mulAdd2(vecAt(r3, 1), u, v, a3, b3)
	}
	for i := n - n%(2*width); i < n; i += width { // at most twice
		u, v := loadPart(x0[i:]), loadPart(x1[i:])
		a0, b0 = mulAdd2(loadPart(w0[i:]), u, v, a0, b0)
		a1, b1 = mulAdd2(loadPart(w1[i:]), u, v, a1, b1)
		a2, b2 = mulAdd2(loadPart(w2[i:]), u, v, a2, b2)
		a3, b3 = mulAdd2(loadPart(w3[i:]), u, v, a3, b3)
	}
	sum4(a0, a1, a2, a3, y0)
	sum4(b0, b1, b2, b3, y1)
}

// mulAdd2 returns w*u + a and w*v + b.
func mulAdd2(w, u, v, a, b vec) (vec, vec) { return w.MulAdd(u, a), w.MulAdd(v, b) }

// dot1x4 is dot2x4 for a single row of x.
func dot1x4(x, w0, w1, w2, w3 []float32, y *[4]float32) {
	n := len(x)
	w0, w1, w2, w3 = w0[:n], w1[:n], w2[:n], w3[:n]
	var a0, a1, a2, a3, b0, b1, b2, b3 vec
	p, r0, r1, r2, r3 := start(x), start(w0), start(w1), start(w2), start(w3)
	for i := range n / (2 * width) {
		if i > 0 {
			p, r0, r1, r2, r3 = skip(p, 2), skip(r0, 2), skip(r1, 2), skip(r2, 2), skip(r3, 2)
		}
		u, v := vecAt(p, 0), vecAt(p, 1)
		a0, b0 = vecAt(r0, 0).MulAdd(u, a0), vecAt(r0, 1).MulAdd(v, b0)
		a1, b1 = vecAt(r1, 0).MulAdd(u, a1), vecAt(r1, 1).MulAdd(v, b1)
		a2, b2 = vecAt(r2, 0).MulAdd(u, a2), vecAt(r2, 1).MulAdd(v, b2)
		a3, b3 = vecAt(r3, 0).MulAdd(u, a3), vecAt(r3, 1).MulAdd(v, b3)
	}
	for i := n - n%(2*width); i < n; i += width { // at most twice
		u := loadPart(x[i:])
		a0 = loadPart(w0[i:]).MulAdd(u, a0)
		a1 = loadPart(w1[i:]).MulAdd(u, a1)
		a2 = loadPart(w2[i:]).MulAdd(u, a2)
		a3 = loadPart(w3[i:]).MulAdd(u, a3)
	}
	sum4(a0.Add(b0), a1.Add(b1), a2.Add(b2), a3.Add(b3), y)
}

// Dot returns the sum of a[i] * b[i].
func Dot(a, b []float32) float32 {
	if len(a) != len(b) {
		badShape("Dot", len(a), len(b))
	}
	n := len(a)
	b = b[:n]
	var s0, s1, s2, s3 vec
	p, q := start(a), start(b)
	for i := range n / (4 * width) {
		if i > 0 {
			p, q = skip(p, 4), skip(q, 4)
		}
		s0 = vecAt(p, 0).MulAdd(vecAt(q, 0), s0)
		s1 = vecAt(p, 1).MulAdd(vecAt(q, 1), s1)
		s2 = vecAt(p, 2).MulAdd(vecAt(q, 2), s2)
		s3 = vecAt(p, 3).MulAdd(vecAt(q, 3), s3)
	}
	for i := n - n%(4*width); i < n; i += width {
		s0 = loadPart(a[i:]).MulAdd(loadPart(b[i:]), s0)
	}
	s := hsum(s0.Add(s1).Add(s2.Add(s3)))
	endVec()
	return s
}

// Axpy adds scale * src to dst.
func Axpy(dst, src []float32, scale float32) {
	if len(dst) != len(src) {
		badShape("Axpy", len(dst), len(src))
	}
	src = src[:len(dst)]
	s := splat(scale)
	i := 0
	for ; i <= len(dst)-width; i += width {
		loadVec(src[i:]).MulAdd(s, loadVec(dst[i:])).Store(dst[i:])
	}
	if i < len(dst) {
		storePart(loadPart(src[i:]).MulAdd(s, loadPart(dst[i:])), dst[i:])
	}
	endVec()
}

// RMSNorm computes dst = x / sqrt(mean(x^2) + eps) * weight. dst may be x.
func RMSNorm(dst, x, weight []float32, eps float32) {
	if len(dst) != len(x) || len(weight) != len(x) {
		badShape("RMSNorm", len(dst), len(x), len(weight))
	}
	scale := splat(float32(1 / math.Sqrt(float64(Dot(x, x))/float64(len(x))+float64(eps))))
	dst, weight = dst[:len(x)], weight[:len(x)]
	i := 0
	for ; i <= len(x)-width; i += width {
		loadVec(x[i:]).Mul(scale).Mul(loadVec(weight[i:])).Store(dst[i:])
	}
	if i < len(x) {
		storePart(loadPart(x[i:]).Mul(scale).Mul(loadPart(weight[i:])), dst[i:])
	}
	endVec()
}

// LayerNorm computes dst = (x - mean) / sqrt(variance + eps) * weight + bias
// with the biased variance. dst may be x.
func LayerNorm(dst, x, weight, bias []float32, eps float32) {
	if len(dst) != len(x) || len(weight) != len(x) || len(bias) != len(x) {
		badShape("LayerNorm", len(dst), len(x), len(weight), len(bias))
	}
	dst, weight, bias = dst[:len(x)], weight[:len(x)], bias[:len(x)]
	perLen := splat(1 / float32(len(x)))
	var sum vec
	for i := 0; i < len(x); i += width {
		sum = sum.Add(loadPart(x[i:]))
	}
	mean := splat(hsum(sum)).Mul(perLen)
	var squares vec
	i := 0
	for ; i <= len(x)-width; i += width {
		d := loadVec(x[i:]).Sub(mean)
		squares = d.MulAdd(d, squares)
	}
	if i < len(x) {
		d := loadPart(x[i:]).Sub(mean).Mul(tailLanes(&onesThenZeros, len(x)-i))
		squares = d.MulAdd(d, squares)
	}
	scale := one.Div(splat(hsum(squares)).MulAdd(perLen, splat(eps)).Sqrt())
	for i = 0; i <= len(x)-width; i += width {
		loadVec(x[i:]).Sub(mean).Mul(scale).MulAdd(loadVec(weight[i:]), loadVec(bias[i:])).Store(dst[i:])
	}
	if i < len(x) {
		storePart(loadPart(x[i:]).Sub(mean).Mul(scale).MulAdd(loadPart(weight[i:]), loadPart(bias[i:])), dst[i:])
	}
	endVec()
}

// Tables for tailLanes.
var (
	onesThenZeros = [2 * maxWidth]float32{1, 1, 1, 1, 1, 1, 1, 1}
	zerosThenInfs = [2 * maxWidth]float32{8: negInf, 9: negInf, 10: negInf, 11: negInf, 12: negInf, 13: negInf, 14: negInf, 15: negInf}
	negInf        = float32(math.Inf(-1))
)

// tailLanes returns a vector with the table's first value in the first n lanes
// and its last value in the others.
func tailLanes(table *[2 * maxWidth]float32, n int) vec {
	return loadVec(table[maxWidth-n:])
}

// ApplyRoPEHalfSplit rotates each head of headDim values in vec to position
// pos, pairing value i with value i+headDim/2, as Qwen3 does in the Hugging Face
// code. The angle of pair i is pos * theta^(-2i/headDim).
func ApplyRoPEHalfSplit(vec []float32, headDim, pos int, theta float64) {
	if headDim <= 0 || headDim%2 != 0 || len(vec)%headDim != 0 {
		badShape("ApplyRoPEHalfSplit", len(vec), headDim)
	}
	rotatePairs(vec, headDim, pos, theta, 1, headDim/2)
}

// ApplyRoPEInterleaved is ApplyRoPEHalfSplit with value 2i paired with value
// 2i+1, as MOSS and Moshi do. maxPeriod is their name for theta.
func ApplyRoPEInterleaved(vec []float32, headDim, pos int, maxPeriod float64) {
	if headDim <= 0 || headDim%2 != 0 || len(vec)%headDim != 0 {
		badShape("ApplyRoPEInterleaved", len(vec), headDim)
	}
	rotatePairs(vec, headDim, pos, maxPeriod, 2, 1)
}

func rotatePairs(x []float32, headDim, pos int, theta float64, step, partner int) {
	angle := float64(pos)
	ratio := math.Pow(theta, -2/float64(headDim))
	for i := range headDim / 2 {
		sin64, cos64 := math.Sincos(angle)
		sin, cos := float32(sin64), float32(cos64)
		angle *= ratio
		for j := i * step; j < len(x); j += headDim {
			a, b := x[j], x[j+partner]
			x[j] = float32(a*cos) - float32(b*sin)
			x[j+partner] = float32(b*cos) + float32(a*sin)
		}
	}
}

// Constants of fastExp and gelu, as vectors because the compiler would
// broadcast them again in each iteration.
var (
	one  = splat(1)
	zero vec

	expMin   = splat(-88.03) // rounds to 2^-127, for which pow2 gives 0
	expMax   = splat(88.37)
	perLn2   = splat(1 / math.Ln2)
	negLn2Hi = splat(-0.693359375) // exact, so that n * negLn2Hi is too
	negLn2Lo = splat(2.12194440e-4)
	// Minimax polynomial for the relative error of e^r, |r| <= ln(2)/2: 7.5e-8.
	exp0 = splat(1.00000007)
	exp1 = splat(0.999999691)
	exp2 = splat(0.499988927)
	exp3 = splat(0.166675765)
	exp4 = splat(0.0419156293)
	exp5 = splat(0.00829761947)

	negHalf = splat(-0.5)
	// Abramowitz and Stegun 7.1.26: erfc(z) = e^(-z^2) * poly(1/(1 + p*z)) for
	// z >= 0, with an absolute error of 1.5e-7. These are p/sqrt(2) and the
	// coefficients halved.
	erfP = splat(0.3275911 / math.Sqrt2)
	erf1 = splat(0.254829592 / 2)
	erf2 = splat(-0.284496736 / 2)
	erf3 = splat(1.421413741 / 2)
	erf4 = splat(-1.453152027 / 2)
	erf5 = splat(1.061405429 / 2)
)

func init() { endVec() } // after the splats above

// fastExp computes e^x. The result is 0 below about -87.7 and stays finite for
// large x. For NaN it depends on the backend: see keepNaN.
func fastExp(x vec) vec {
	x = x.Max(expMin).Min(expMax)
	n := x.Mul(perLn2).Round()
	r := n.MulAdd(negLn2Lo, n.MulAdd(negLn2Hi, x))
	p := r.MulAdd(exp5, exp4).MulAdd(r, exp3).MulAdd(r, exp2).MulAdd(r, exp1).MulAdd(r, exp0)
	return p.Mul(pow2(n))
}

// SoftmaxInPlace replaces x by e^x[i] / sum(e^x[j]). A value of -Inf gives 0;
// if there are only such values or any value is NaN, all results are NaN, as in
// PyTorch.
func SoftmaxInPlace(x []float32) { softmax(x, 1) }

// softmax computes the softmax of scale * x in place.
func softmax(x []float32, scale float32) {
	if len(x) == 0 {
		return
	}
	peak, s := splat(negInf), splat(scale)
	full := len(x) - len(x)%width
	for i := 0; i < full; i += width {
		v := loadVec(x[i:]).Mul(s)
		v.Store(x[i:])
		peak = peak.Max(v)
	}
	var unused vec // -Inf in the lanes past the end, 0 in the others
	if full < len(x) {
		unused = tailLanes(&zerosThenInfs, len(x)-full)
		v := loadPart(x[full:]).Mul(s)
		storePart(v, x[full:])
		peak = peak.Max(v.Add(unused))
	}
	peak = splat(hmax(peak))
	var sum vec
	for i := 0; i < full; i += width {
		d := loadVec(x[i:]).Sub(peak)
		v := keepNaN(fastExp(d), d)
		v.Store(x[i:])
		sum = sum.Add(v)
	}
	if full < len(x) {
		d := loadPart(x[full:]).Sub(peak).Add(unused)
		v := keepNaN(fastExp(d), d)
		storePart(v, x[full:])
		sum = sum.Add(v)
	}
	norm := one.Div(splat(hsum(sum)))
	for i := 0; i < full; i += width {
		loadVec(x[i:]).Mul(norm).Store(x[i:])
	}
	if full < len(x) {
		storePart(loadPart(x[full:]).Mul(norm), x[full:])
	}
	endVec()
}

// SiLUMulInPlace computes gate = silu(gate) * up, the gate of SwiGLU.
func SiLUMulInPlace(gate, up []float32) {
	if len(gate) != len(up) {
		badShape("SiLUMulInPlace", len(gate), len(up))
	}
	up = up[:len(gate)]
	i := 0
	for ; i <= len(gate)-width; i += width {
		silu(loadVec(gate[i:])).Mul(loadVec(up[i:])).Store(gate[i:])
	}
	if i < len(gate) {
		storePart(silu(loadPart(gate[i:])).Mul(loadPart(up[i:])), gate[i:])
	}
	endVec()
}

func silu(x vec) vec {
	return x.Div(one.Add(fastExp(zero.Sub(x))))
}

// ReLUInPlace computes max(x, 0).
func ReLUInPlace(x []float32) {
	i := 0
	for ; i <= len(x)-width; i += width {
		v := loadVec(x[i:])
		keepNaN(v.Max(zero), v).Store(x[i:])
	}
	if i < len(x) {
		v := loadPart(x[i:])
		storePart(keepNaN(v.Max(zero), v), x[i:])
	}
	endVec()
}

// GELUInPlace computes x * (1 + erf(x/sqrt(2))) / 2, which is PyTorch's
// nn.GELU() and not its tanh approximation.
func GELUInPlace(x []float32) {
	i := 0
	for ; i <= len(x)-width; i += width {
		gelu(loadVec(x[i:])).Store(x[i:])
	}
	if i < len(x) {
		storePart(gelu(loadPart(x[i:])), x[i:])
	}
	endVec()
}

// gelu computes max(x, 0) - |x| * erfc(|x|/sqrt(2)) / 2.
func gelu(x vec) vec {
	a := x.Abs()
	t := one.Div(a.MulAdd(erfP, one))
	p := t.MulAdd(erf5, erf4).MulAdd(t, erf3).MulAdd(t, erf2).MulAdd(t, erf1).Mul(t)
	e := fastExp(a.Mul(a).Mul(negHalf))
	return x.Max(zero).Sub(p.Mul(e).Mul(a))
}

// CausalAttnHead computes the attention of one query over the cached positions
// [kStart, kEnd): out = sum of softmax(scale * q.k_t)[t] * v_t. kBuf and vBuf
// hold headDim values for each position, starting with position 0. scores is
// scratch space for kEnd-kStart values. No positions give zeros, and a score of
// NaN gives only NaN.
func CausalAttnHead(q, kBuf, vBuf, out, scores []float32, kStart, kEnd, headDim int, scale float32) {
	if headDim <= 0 || kStart < 0 || kEnd < kStart || len(q) != headDim || len(out) != headDim ||
		len(kBuf) < kEnd*headDim || len(vBuf) < kEnd*headDim || len(scores) < kEnd-kStart {
		badShape("CausalAttnHead", headDim, kStart, kEnd, len(q), len(kBuf), len(vBuf), len(out), len(scores))
	}
	n := kEnd - kStart
	scores = scores[:n]
	mulRows(q, 1, kBuf[kStart*headDim:], headDim, n, scores, 0, n)
	softmax(scores, scale)
	weightedSum(out, vBuf[kStart*headDim:], scores)
}

// weightedSum computes out = sum of s[t] * v[t], v being a matrix with a row of
// len(out) values for each t. It keeps the sums of several columns in registers.
func weightedSum(out, v, s []float32) {
	n := len(out)
	v = v[:n*len(s)]
	c := 0
	for ; c <= n-8*width; c += 8 * width {
		var a0, a1, a2, a3, a4, a5, a6, a7 vec
		r := start(v[min(c, len(v)):])
		for t := range s {
			if t > 0 {
				r = unsafe.Add(r, 4*n)
			}
			p := splat(s[t])
			a0 = vecAt(r, 0).MulAdd(p, a0)
			a1 = vecAt(r, 1).MulAdd(p, a1)
			a2 = vecAt(r, 2).MulAdd(p, a2)
			a3 = vecAt(r, 3).MulAdd(p, a3)
			a4 = vecAt(r, 4).MulAdd(p, a4)
			a5 = vecAt(r, 5).MulAdd(p, a5)
			a6 = vecAt(r, 6).MulAdd(p, a6)
			a7 = vecAt(r, 7).MulAdd(p, a7)
		}
		o := out[c:][:8*width]
		a0.Store(o)
		a1.Store(o[width:])
		a2.Store(o[2*width:])
		a3.Store(o[3*width:])
		a4.Store(o[4*width:])
		a5.Store(o[5*width:])
		a6.Store(o[6*width:])
		a7.Store(o[7*width:])
	}
	for ; c < n; c += width {
		var a vec
		for t := range s {
			a = loadPart(v[t*n+c:(t+1)*n]).MulAdd(splat(s[t]), a)
		}
		storePart(a, out[c:])
	}
	endVec()
}
