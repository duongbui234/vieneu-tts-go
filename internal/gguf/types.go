package gguf

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/bits"
)

// ggml tensor types that this package can decode.
const (
	TypeF32  uint32 = 0
	TypeF16  uint32 = 1
	TypeQ8_0 uint32 = 8
	TypeBF16 uint32 = 30
)

// A Q8_0 block is an F16 scale followed by 32 int8 values.
const (
	q8BlockLen   = 32
	q8BlockBytes = 2 + q8BlockLen
)

// Tensor is one tensor of a GGUF file, still in its stored encoding.
type Tensor struct {
	Name     string
	Shape    []int // PyTorch order: the last dimension is contiguous in Data
	GGMLType uint32
	// Data is little-endian and may alias the buffer given to Parse, so
	// neither may be modified while the other is in use.
	Data []byte
}

// NumElems returns the product of the dimensions, which is 1 for a scalar,
// or 0 if Shape is not valid.
func (t *Tensor) NumElems() int {
	n, _ := elemCount(t.Shape)
	return n
}

// Q8Matrix is a Q8_0 matrix with scales and values split into separate slices.
// Block b of row r is at index r*Blocks+b of both.
type Q8Matrix struct {
	Rows, Cols int
	Blocks     int // blocks per row, Cols/32
	Scales     []float32
	Qs         [][32]int8
}

// F32Matrix is a row-major matrix.
type F32Matrix struct {
	Rows, Cols int
	Data       []float32
}

// ToQ8Matrix unpacks a rank 2 Q8_0 tensor without dequantizing it.
func (t *Tensor) ToQ8Matrix() (*Q8Matrix, error) {
	if t.GGMLType != TypeQ8_0 || len(t.Shape) != 2 || t.Shape[1]%q8BlockLen != 0 {
		return nil, fmt.Errorf("gguf: tensor %q (type %d, shape %v) is not a Q8_0 matrix with whole blocks in each row", t.Name, t.GGMLType, t.Shape)
	}
	n, err := t.check()
	if err != nil {
		return nil, err
	}
	m := &Q8Matrix{
		Rows:   t.Shape[0],
		Cols:   t.Shape[1],
		Blocks: t.Shape[1] / q8BlockLen,
		Scales: make([]float32, n/q8BlockLen),
		Qs:     make([][32]int8, n/q8BlockLen),
	}
	for i := range m.Qs {
		block := t.Data[i*q8BlockBytes:][:q8BlockBytes]
		m.Scales[i] = F16ToF32(binary.LittleEndian.Uint16(block))
		q := &m.Qs[i]
		for j, b := range block[2:] {
			q[j] = int8(b)
		}
	}
	return m, nil
}

// ToF32Matrix decodes a rank 2 tensor of any supported type.
func (t *Tensor) ToF32Matrix() (*F32Matrix, error) {
	if len(t.Shape) != 2 {
		return nil, fmt.Errorf("gguf: tensor %q has shape %v, want rank 2", t.Name, t.Shape)
	}
	data, err := t.ToF32Slice()
	if err != nil {
		return nil, err
	}
	return &F32Matrix{Rows: t.Shape[0], Cols: t.Shape[1], Data: data}, nil
}

// ToF32Slice decodes a tensor of any supported type and rank into a new slice,
// dequantizing Q8_0.
func (t *Tensor) ToF32Slice() ([]float32, error) {
	n, err := t.check()
	if err != nil {
		return nil, err
	}
	out := make([]float32, n)
	switch t.GGMLType {
	case TypeF32:
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(t.Data[4*i:]))
		}
	case TypeF16:
		for i := range out {
			out[i] = F16ToF32(binary.LittleEndian.Uint16(t.Data[2*i:]))
		}
	case TypeBF16:
		for i := range out {
			out[i] = BF16ToF32(binary.LittleEndian.Uint16(t.Data[2*i:]))
		}
	case TypeQ8_0:
		for i := range n / q8BlockLen {
			block := t.Data[i*q8BlockBytes:][:q8BlockBytes]
			scale := F16ToF32(binary.LittleEndian.Uint16(block))
			dst := out[i*q8BlockLen:][:q8BlockLen]
			for j, b := range block[2:] {
				dst[j] = scale * float32(int8(b))
			}
		}
	}
	return out, nil
}

// check returns the element count once Shape, GGMLType and Data agree, as
// callers can build a Tensor themselves.
func (t *Tensor) check() (int, error) {
	n, ok := elemCount(t.Shape)
	if !ok {
		return 0, fmt.Errorf("gguf: tensor %q has an invalid shape %v", t.Name, t.Shape)
	}
	size, err := byteSize(t.GGMLType, n)
	if err != nil {
		return 0, fmt.Errorf("gguf: tensor %q: %w", t.Name, err)
	}
	if len(t.Data) != size {
		return 0, fmt.Errorf("gguf: tensor %q has %d bytes of data, want %d for shape %v", t.Name, len(t.Data), size, t.Shape)
	}
	return n, nil
}

// elemCount multiplies the dimensions. It fails on a dimension below 1, and on
// a count so large that a size in bytes could overflow int.
func elemCount(shape []int) (n int, ok bool) {
	prod := uint64(1)
	for _, d := range shape {
		if d < 1 {
			return 0, false
		}
		hi, lo := bits.Mul64(prod, uint64(d))
		if hi != 0 || lo > math.MaxInt/4 {
			return 0, false
		}
		prod = lo
	}
	return int(prod), true
}

// byteSize returns the encoded size of n elements, n being from elemCount.
func byteSize(typ uint32, n int) (int, error) {
	switch typ {
	case TypeF32:
		return 4 * n, nil
	case TypeF16, TypeBF16:
		return 2 * n, nil
	case TypeQ8_0:
		if n%q8BlockLen != 0 {
			return 0, fmt.Errorf("%d elements do not fill whole Q8_0 blocks", n)
		}
		return n / q8BlockLen * q8BlockBytes, nil
	}
	return 0, fmt.Errorf("unsupported ggml type %d", typ)
}

// F16ToF32 converts an IEEE 754 half-precision value, which is always exact.
func F16ToF32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32(h>>10) & 0x1f
	man := uint32(h & 0x3ff)
	switch exp {
	case 0: // zero or subnormal: man * 2^-24
		return math.Float32frombits(sign | math.Float32bits(float32(man)*0x1p-24))
	case 0x1f: // infinity or NaN
		return math.Float32frombits(sign | 0x7f800000 | man<<13)
	}
	return math.Float32frombits(sign | (exp+127-15)<<23 | man<<13)
}

// BF16ToF32 converts a bfloat16 value, which is the upper half of a float32.
func BF16ToF32(h uint16) float32 {
	return math.Float32frombits(uint32(h) << 16)
}
