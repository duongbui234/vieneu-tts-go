//go:build goexperiment.simd && arm64

package kernels

import (
	"simd/archsimd"
	"unsafe"
)

const (
	width   = 4
	backend = "arm64-neon-archsimd"
)

type vec = archsimd.Float32x4

func loadVec(s []float32) vec { return archsimd.LoadFloat32x4(s) }

func loadPart(s []float32) vec {
	v, _ := archsimd.LoadFloat32x4Part(s)
	return v
}

func storePart(v vec, s []float32) { v.StorePart(s) }

func splat(x float32) vec { return archsimd.BroadcastFloat32x4(x) }

func endVec() {}

func pow2(n vec) vec {
	return n.ConvertToInt32().Add(expBias).ShiftAllLeft(23).ToBits().BitsToFloat32()
}

var expBias = archsimd.BroadcastInt32x4(127)

// keepNaN has nothing to do, as FMAX and FMIN pass NaN on.
func keepNaN(y, _ vec) vec { return y }

func hsum(v vec) float32 {
	h := v.ConcatAddPairs(v)
	return h.ConcatAddPairs(h).GetElem(0)
}

func hmax(v vec) float32 { return v.ReduceMax() }

func sum4(a, b, c, d vec, dst *[4]float32) {
	a.ConcatAddPairs(b).ConcatAddPairs(c.ConcatAddPairs(d)).StoreArray(dst)
}

// q8Dot2 returns the products of x with two rows of Q8_0 blocks. The products
// of a block are summed before its scale is applied.
//
// The int8 values are widened by moving each to the top byte of a 32-bit lane,
// which takes half as many instructions as extending them twice. This makes them
// 2^24 times as large, and that is exact, so it is undone at the end.
func q8Dot2(q0, q1 [][32]int8, s0, s1, x []float32) (float32, float32) {
	n := len(q0)
	q1, s0, s1, x = q1[:n], s0[:n], s1[:n], x[:32*n]
	px, p0, p1 := start(x), unsafe.Pointer(unsafe.SliceData(q0)), unsafe.Pointer(unsafe.SliceData(q1))
	i0, i1, i2, i3 := topBytes(0), topBytes(4), topBytes(8), topBytes(12)
	var a0, a1 vec
	for b := range n {
		if b > 0 {
			px, p0, p1 = skip(px, 8), unsafe.Add(p0, 32), unsafe.Add(p1, 32)
		}
		x0, x1, x2, x3 := vecAt(px, 0), vecAt(px, 1), vecAt(px, 2), vecAt(px, 3)
		x4, x5, x6, x7 := vecAt(px, 4), vecAt(px, 5), vecAt(px, 6), vecAt(px, 7)

		q, r := *(*archsimd.Int8x16)(p0), *(*archsimd.Int8x16)(unsafe.Add(p0, 16))
		t := widen(r, i2).MulAdd(x6, widen(r, i0).MulAdd(x4, widen(q, i2).MulAdd(x2, widen(q, i0).Mul(x0))))
		u := widen(r, i3).MulAdd(x7, widen(r, i1).MulAdd(x5, widen(q, i3).MulAdd(x3, widen(q, i1).Mul(x1))))
		a0 = t.Add(u).MulAdd(splat(s0[b]), a0)

		q, r = *(*archsimd.Int8x16)(p1), *(*archsimd.Int8x16)(unsafe.Add(p1, 16))
		t = widen(r, i2).MulAdd(x6, widen(r, i0).MulAdd(x4, widen(q, i2).MulAdd(x2, widen(q, i0).Mul(x0))))
		u = widen(r, i3).MulAdd(x7, widen(r, i1).MulAdd(x5, widen(q, i3).MulAdd(x3, widen(q, i1).Mul(x1))))
		a1 = t.Add(u).MulAdd(splat(s1[b]), a1)
	}
	return hsum(a0) * 0x1p-24, hsum(a1) * 0x1p-24
}

// dequantize computes the values of Q8_0 blocks.
func dequantize(q [][32]int8, scales, dst []float32) {
	n := len(q)
	scales, dst = scales[:n], dst[:32*n]
	p, d := unsafe.Pointer(unsafe.SliceData(q)), start(dst)
	i0, i1, i2, i3 := topBytes(0), topBytes(4), topBytes(8), topBytes(12)
	unscale := splat(0x1p-24)
	for b := range n {
		if b > 0 {
			p, d = unsafe.Add(p, 32), skip(d, 8)
		}
		s := splat(scales[b]).Mul(unscale)
		q, r := *(*archsimd.Int8x16)(p), *(*archsimd.Int8x16)(unsafe.Add(p, 16))
		*(*vec)(d) = widen(q, i0).Mul(s)
		*(*vec)(skip(d, 1)) = widen(q, i1).Mul(s)
		*(*vec)(skip(d, 2)) = widen(q, i2).Mul(s)
		*(*vec)(skip(d, 3)) = widen(q, i3).Mul(s)
		*(*vec)(skip(d, 4)) = widen(r, i0).Mul(s)
		*(*vec)(skip(d, 5)) = widen(r, i1).Mul(s)
		*(*vec)(skip(d, 6)) = widen(r, i2).Mul(s)
		*(*vec)(skip(d, 7)) = widen(r, i3).Mul(s)
	}
}

// topBytes returns the indices with which widen picks values i to i+3.
func topBytes(i int8) archsimd.Int8x16 {
	return archsimd.LoadInt8x16Array(&[16]int8{-1, -1, -1, i, -1, -1, -1, i + 1, -1, -1, -1, i + 2, -1, -1, -1, i + 3})
}

// widen returns four values of q as float32, times 2^24. An index of -1 gives a
// zero byte.
func widen(q, indices archsimd.Int8x16) vec {
	return q.LookupOrZero(indices).ToBits().ReshapeToUint32s().BitsToInt32().ConvertToFloat32()
}
