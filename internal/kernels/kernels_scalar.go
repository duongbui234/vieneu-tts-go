//go:build !(goexperiment.simd && (amd64.v3 || arm64))

package kernels

import "math"

const (
	width   = 1
	backend = "scalar"
)

// vec has the methods of archsimd's vectors that kernels.go uses.
type vec float32

func (v vec) Add(w vec) vec { return v + w }
func (v vec) Sub(w vec) vec { return v - w }
func (v vec) Mul(w vec) vec { return v * w }
func (v vec) Div(w vec) vec { return v / w }
func (v vec) Max(w vec) vec { return max(v, w) }
func (v vec) Min(w vec) vec { return min(v, w) }
func (v vec) Abs() vec      { return vec(math.Abs(float64(v))) }
func (v vec) Sqrt() vec     { return vec(math.Sqrt(float64(v))) }
func (v vec) Round() vec    { return vec(math.RoundToEven(float64(v))) }

// MulAdd returns v*w + z, which some architectures round only once.
func (v vec) MulAdd(w, z vec) vec { return v*w + z }

func (v vec) Store(s []float32) { s[0] = float32(v) }

func loadVec(s []float32) vec      { return vec(s[0]) }
func loadPart(s []float32) vec     { return vec(s[0]) }
func storePart(v vec, s []float32) { s[0] = float32(v) }
func splat(x float32) vec          { return vec(x) }
func hsum(v vec) float32           { return float32(v) }
func hmax(v vec) float32           { return float32(v) }
func endVec()                      {}

func pow2(n vec) vec { return vec(math.Float32frombits(uint32(int32(n)+127) << 23)) }

// keepNaN has nothing to do, as max and min pass NaN on.
func keepNaN(y, _ vec) vec { return y }

func sum4(a, b, c, d vec, dst *[4]float32) {
	*dst = [4]float32{float32(a), float32(b), float32(c), float32(d)}
}

// q8Dot2 returns the products of x with two rows of Q8_0 blocks. The products
// of a block are summed before its scale is applied.
func q8Dot2(q0, q1 [][32]int8, s0, s1, x []float32) (y0, y1 float32) {
	q1, s0, s1 = q1[:len(q0)], s0[:len(q0)], s1[:len(q0)]
	for b := range q0 {
		x, r0, r1 := (*[32]float32)(x[32*b:]), &q0[b], &q1[b]
		var t0, t1 float32
		for i, v := range x {
			t0 += float32(r0[i]) * v
			t1 += float32(r1[i]) * v
		}
		y0 += t0 * s0[b]
		y1 += t1 * s1[b]
	}
	return y0, y1
}

// dequantize computes the values of Q8_0 blocks.
func dequantize(q [][32]int8, scales, dst []float32) {
	for b := range q {
		s, d := scales[b], (*[32]float32)(dst[32*b:])
		for i, v := range q[b] {
			d[i] = float32(v) * s
		}
	}
}
