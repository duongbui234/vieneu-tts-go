//go:build goexperiment.simd && amd64.v3

package kernels

import (
	"simd/archsimd"
	"unsafe"
)

// amd64.v3 implies AVX2, FMA and F16C. Methods that need more, which are most of
// those marked AVX512 in archsimd, must not be used here.

const (
	width   = 8
	backend = "amd64-avx2-archsimd"
)

type vec = archsimd.Float32x8

func loadVec(s []float32) vec { return archsimd.LoadFloat32x8(s) }

// loadPart does not use archsimd.LoadFloat32x8Part, which in Go 1.27.5 loads all
// 8 lanes before it masks them, and so crashes next to an unmapped page.
func loadPart(s []float32) vec {
	if len(s) >= width {
		return loadVec(s)
	}
	var buf [width]float32
	copy(buf[:], s)
	return archsimd.LoadFloat32x8Array(&buf)
}

func storePart(v vec, s []float32) { v.StorePart(s) }

func splat(x float32) vec { return archsimd.BroadcastFloat32x8(x) }

func endVec() { archsimd.ClearAVXUpperBits() }

func pow2(n vec) vec {
	return n.ConvertToInt32().Add(expBias).ShiftAllLeft(23).AsFloat32x8()
}

var expBias = archsimd.BroadcastInt32x8(127)

// keepNaN returns y with NaN in the lanes where x is NaN. fastExp loses it
// there, as VMAXPS returns its second operand if either is NaN, and Go 1.27.5
// may swap the operands.
func keepNaN(y, x vec) vec { return x.IfElse(x.IsNaN(), y) }

func hsum(v vec) float32 {
	h := v.GetLo().Add(v.GetHi())
	h = h.ConcatAddPairs(h)
	return h.ConcatAddPairs(h).GetElem(0)
}

func hmax(v vec) float32 {
	h := v.GetLo().Max(v.GetHi())
	h = h.Max(h.ConcatPermuteScalars(2, 3, 2, 3, h))
	return h.Max(h.ConcatPermuteScalars(1, 1, 1, 1, h)).GetElem(0)
}

func sum4(a, b, c, d vec, dst *[4]float32) {
	h := a.ConcatAddPairsGrouped(b).ConcatAddPairsGrouped(c.ConcatAddPairsGrouped(d))
	h.GetLo().Add(h.GetHi()).StoreArray(dst)
}

// q8Dot2 returns the products of x with two rows of Q8_0 blocks. The products
// of a block are summed before its scale is applied.
func q8Dot2(q0, q1 [][32]int8, s0, s1, x []float32) (float32, float32) {
	n := len(q0)
	q1, s0, s1, x = q1[:n], s0[:n], s1[:n], x[:32*n]
	px, p0, p1 := start(x), unsafe.Pointer(unsafe.SliceData(q0)), unsafe.Pointer(unsafe.SliceData(q1))
	var a0, a1 vec
	for b := range n {
		if b > 0 {
			px, p0, p1 = skip(px, 4), unsafe.Add(p0, 32), unsafe.Add(p1, 32)
		}
		x0, x1, x2, x3 := vecAt(px, 0), vecAt(px, 1), vecAt(px, 2), vecAt(px, 3)

		w0, w1, w2, w3 := widen(p0)
		t := w3.MulAdd(x3, w2.MulAdd(x2, w1.MulAdd(x1, w0.Mul(x0))))
		a0 = t.MulAdd(splat(s0[b]), a0)

		w0, w1, w2, w3 = widen(p1)
		t = w3.MulAdd(x3, w2.MulAdd(x2, w1.MulAdd(x1, w0.Mul(x0))))
		a1 = t.MulAdd(splat(s1[b]), a1)
	}
	y0, y1 := hsum(a0), hsum(a1)
	endVec()
	return y0, y1
}

// dequantize computes the values of Q8_0 blocks.
func dequantize(q [][32]int8, scales, dst []float32) {
	n := len(q)
	scales, dst = scales[:n], dst[:32*n]
	p, d := unsafe.Pointer(unsafe.SliceData(q)), start(dst)
	for b := range n {
		if b > 0 {
			p, d = unsafe.Add(p, 32), skip(d, 4)
		}
		s := splat(scales[b])
		w0, w1, w2, w3 := widen(p)
		*(*vec)(d) = w0.Mul(s)
		*(*vec)(skip(d, 1)) = w1.Mul(s)
		*(*vec)(skip(d, 2)) = w2.Mul(s)
		*(*vec)(skip(d, 3)) = w3.Mul(s)
	}
}

// widen converts the block at q to float32. It extends 8 values at a time
// straight from memory, because extending 16 and splitting the result takes
// twice as many shuffles, of which the CPU does one per cycle. The upper half
// of the last load is moved down instead of loaded, which would read past the
// block.
func widen(q unsafe.Pointer) (a, b, c, d vec) {
	last := *(*archsimd.Int8x16)(unsafe.Add(q, 16))
	hi := last.AsInt64x2()
	hi = hi.InterleaveHi(hi)
	return (*archsimd.Int8x16)(q).ExtendLo8ToInt32().ConvertToFloat32(),
		(*archsimd.Int8x16)(unsafe.Add(q, 8)).ExtendLo8ToInt32().ConvertToFloat32(),
		last.ExtendLo8ToInt32().ConvertToFloat32(),
		hi.AsInt8x16().ExtendLo8ToInt32().ConvertToFloat32()
}
