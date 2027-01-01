package moss

import (
	"fmt"
	"math"

	"github.com/duongbui234/vieneu-tts-go/internal/gguf"
	"github.com/duongbui234/vieneu-tts-go/internal/kernels"
)

// quantizer is the residual LFQ: each codebook codes what the ones before it
// left over. Its convolutions have a kernel of one, so they are matrices.
type quantizer struct {
	size, dim, rvqDim int // entries of a codebook, and the dimensions of them and of a residual

	in, out conv // to and from the residual's dimension
	books   [numCodebooks]codebook
	// all is the sum of the out projections of the codebooks, as one matrix
	// that takes the chosen vectors side by side.
	all conv
}

type codebook struct {
	in, out conv
	vectors []float32       // [size, dim]
	unit    *gguf.F32Matrix // the vectors divided by their lengths
	half    []float32       // half the squared lengths of unit's rows: 0.5, or 0 for a zero vector
}

// conv is a matrix and a bias for each of its rows.
type conv struct {
	w    *gguf.F32Matrix
	bias []float32
}

// apply computes y[m, rows] = x[m, cols] * w^T + bias.
func (c *conv) apply(pool *kernels.Pool, x []float32, m int, y []float32) {
	kernels.MatMulF32Transpose(pool, x, m, c.w, y)
	for i := range m {
		kernels.Axpy(y[i*c.w.Rows:][:c.w.Rows], c.bias, 1)
	}
}

func (l *loader) quantizer(cfg quantizerConfig) *quantizer {
	size, dim, rvq := cfg.CodebookSize, cfg.CodebookDim, cfg.RVQDim
	q := &quantizer{
		size: size, dim: dim, rvqDim: rvq,
		in:  l.conv("quantizer.input_proj", rvq, cfg.InputDim),
		out: l.conv("quantizer.output_proj", cfg.OutputDim, rvq),
	}
	for i := range q.books {
		p := fmt.Sprintf("quantizer.quantizers.%d.", i)
		q.books[i] = codebook{
			in:      l.conv(p+"in_proj", dim, rvq),
			out:     l.conv(p+"out_proj", rvq, dim),
			vectors: l.tensor(p+"codebook.weight", size, dim),
		}
	}
	if l.err != nil {
		return nil
	}
	q.all = conv{newMatrix(rvq, numCodebooks*dim), make([]float32, rvq)}
	for i := range q.books {
		b := &q.books[i]
		for r := range rvq {
			copy(q.all.w.Data[(r*numCodebooks+i)*dim:], b.out.w.Data[r*dim:][:dim])
		}
		kernels.Axpy(q.all.bias, b.out.bias, 1)
		b.unit = newMatrix(size, dim)
		copy(b.unit.Data, b.vectors)
		b.half = make([]float32, size)
		for r := range size {
			u := b.unit.Data[r*dim:][:dim]
			normalize(u)
			b.half[r] = kernels.Dot(u, u) / 2
		}
	}
	return q
}

// conv loads a weight-normalized convolution.
func (l *loader) conv(name string, out, in int) conv {
	c := conv{bias: l.tensor(name+".bias", out)}
	g := l.tensor(name+".parametrizations.weight.original0", out, 1, 1)
	v := l.tensor(name+".parametrizations.weight.original1", out, in, 1)
	if l.err != nil {
		return c
	}
	w, err := weightNorm(g, v, in)
	if err != nil {
		l.err = fmt.Errorf("%s: %w", name, err)
		return c
	}
	c.w = &gguf.F32Matrix{Rows: out, Cols: in, Data: w}
	return c
}

// weightNorm returns the matrix whose row r is row r of v scaled to the length
// g[r]. None of its values is larger than that, so finite weights stay finite.
func weightNorm(g, v []float32, cols int) ([]float32, error) {
	w := make([]float32, len(v))
	for r := range g {
		row := v[r*cols:][:cols]
		var squares float64
		for _, x := range row {
			squares += float64(float64(x) * float64(x))
		}
		scale := float64(g[r]) / math.Sqrt(squares)
		if math.IsNaN(scale) || math.IsInf(scale, 0) {
			return nil, fmt.Errorf("weight norm: row %d has no direction", r)
		}
		for i, x := range row {
			w[r*cols+i] = float32(float64(x) * scale)
		}
	}
	return w, nil
}

// normalize divides x by its length, as torch.nn.functional.normalize does.
func normalize(x []float32) {
	n := max(float32(math.Sqrt(float64(kernels.Dot(x, x)))), 1e-12)
	for i := range x {
		x[i] /= n
	}
}

// decodeScratch returns the number of scratch values that decode needs for a
// number of frames.
func (q *quantizer) decodeScratch(frames int) int {
	return frames * (numCodebooks*q.dim + q.rvqDim)
}

// decode computes the decoder's input y[len(codes), output_dim]. The codes must
// be valid.
func (q *quantizer) decode(pool *kernels.Pool, codes [][numCodebooks]int32, y, scratch []float32) {
	n, d := len(codes), q.dim
	chosen, sum := scratch[:n*numCodebooks*d], scratch[n*numCodebooks*d:][:n*q.rvqDim]
	for i := range codes {
		for j, code := range codes[i] {
			copy(chosen[(i*numCodebooks+j)*d:][:d], q.books[j].vectors[int(code)*d:])
		}
	}
	q.all.apply(pool, chosen, n, sum)
	q.out.apply(pool, sum, n, y)
}

// encodeScratch returns the number of scratch values that encode makes for a
// number of frames.
func (q *quantizer) encodeScratch(frames int) int {
	return frames * (2*q.rvqDim + q.dim + q.size)
}

// encode finds the codes of x[len(codes), input_dim], the encoder's output.
func (q *quantizer) encode(pool *kernels.Pool, x []float32, codes [][numCodebooks]int32) {
	n, d := len(codes), q.dim
	scratch := make([]float32, q.encodeScratch(n))
	part := func(size int) []float32 {
		p := scratch[:size:size]
		scratch = scratch[size:]
		return p
	}
	residual, step, z, scores := part(n*q.rvqDim), part(n*q.rvqDim), part(n*d), part(n*q.size)
	q.in.apply(pool, x, n, residual)
	for j := range q.books {
		b := &q.books[j]
		b.in.apply(pool, residual, n, z)
		for i := range n {
			normalize(z[i*d:][:d])
		}
		kernels.MatMulF32Transpose(pool, z, n, b.unit, scores)
		for i := range n {
			// |z - u|^2 is smallest where z.u - |u|^2/2 is largest.
			best, bestScore := 0, float32(math.Inf(-1))
			for c, s := range scores[i*q.size:][:q.size] {
				if s -= b.half[c]; s > bestScore {
					best, bestScore = c, s
				}
			}
			codes[i][j] = int32(best)
			copy(z[i*d:][:d], b.vectors[best*d:])
		}
		b.out.apply(pool, z, n, step)
		kernels.Axpy(residual, step, -1)
	}
}
