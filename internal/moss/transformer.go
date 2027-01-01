package moss

import (
	"fmt"
	"math"
	"sync/atomic"

	"github.com/duongbui234/vieneu-tts-go/internal/gguf"
	"github.com/duongbui234/vieneu-tts-go/internal/kernels"
)

const (
	// maxFrames is the number of frames that go through the codec at a time.
	maxFrames = 32
	// maxBlock is the number of tokens that a worker takes at a time. Shorter
	// blocks have an even size too: the kernels work on pairs of rows and round
	// a single one differently, so the split would change the result.
	maxBlock = 16

	normEps = 1e-5
)

// patch joins each size tokens of a channel into one: src is [n*size, dim] and
// dst is [n, dim*size], with the values of a channel next to each other.
func patch(dst, src []float32, dim, size int) { transposeEach(dst, src, size, dim) }

// unpatch undoes patch.
func unpatch(dst, src []float32, dim, size int) { transposeEach(dst, src, dim, size) }

// transposeEach transposes each rows x cols matrix in src.
func transposeEach(dst, src []float32, rows, cols int) {
	if rows == 1 || cols == 1 {
		copy(dst, src)
		return
	}
	for n := rows * cols; len(src) > 0; dst, src = dst[n:], src[n:] {
		for r := range rows {
			for c, v := range src[r*cols:][:cols] {
				dst[c*rows+r] = v
			}
		}
	}
}

// transformer is a causal transformer with a projection at either end. Token t
// attends to the tokens (t-context, t].
type transformer struct {
	inDim, outDim, dim, heads, headDim, ffDim, context int
	maxPeriod                                          float64

	in, out *gguf.F32Matrix
	layers  []layer
}

// layer computes x += attnOut(attention(attnIn(norm1(x)))) and then
// x += ff2(gelu(ff1(norm2(x)))). The layer scales are part of attnOut and ff2.
type layer struct {
	norm1, norm2    norm
	attnIn, attnOut *gguf.F32Matrix // attnIn gives the query, the key and the value
	ff1, ff2        *gguf.F32Matrix
}

type norm struct{ weight, bias []float32 }

func (l *loader) transformer(name string, m *moduleConfig) *transformer {
	d := m.DModel
	t := &transformer{
		inDim: m.InputDimension, outDim: m.OutputDimension, dim: d, heads: m.NumHeads, headDim: d / m.NumHeads,
		ffDim: m.DimFeedforward, context: m.context, maxPeriod: m.MaxPeriod,
		in:  l.matrix(name+".input_proj.weight", d, m.InputDimension),
		out: l.matrix(name+".output_proj.weight", m.OutputDimension, d),
	}
	for i := 0; i < m.NumLayers && l.err == nil; i++ {
		p := fmt.Sprintf("%s.transformer.layers.%d.", name, i)
		t.layers = append(t.layers, layer{
			norm1:   norm{l.tensor(p+"norm1.weight", d), l.tensor(p+"norm1.bias", d)},
			norm2:   norm{l.tensor(p+"norm2.weight", d), l.tensor(p+"norm2.bias", d)},
			attnIn:  l.matrix(p+"self_attn.in_proj.weight", 3*d, d),
			attnOut: l.scaledMatrix(p+"self_attn.out_proj.weight", p+"layer_scale_1.scale", d, d),
			ff1:     l.matrix(p+"ffn.0.weight", m.DimFeedforward, d),
			ff2:     l.scaledMatrix(p+"ffn.2.weight", p+"layer_scale_2.scale", d, m.DimFeedforward),
		})
	}
	return t
}

// scaledMatrix loads a matrix and multiplies each row by its value in scale.
func (l *loader) scaledMatrix(name, scale string, rows, cols int) *gguf.F32Matrix {
	m, s := l.matrix(name, rows, cols), l.tensor(scale, rows)
	if l.err != nil {
		return nil
	}
	for r, f := range s {
		row := m.Data[r*cols:][:cols]
		for i := range row {
			if row[i] = float32(row[i] * f); row[i]-row[i] != 0 { // float32 keeps ARM from fusing the two
				l.err = fmt.Errorf("tensor %q overflows when scaled by %q", tensorPrefix+name, tensorPrefix+scale)
				return nil
			}
		}
	}
	return m
}

// transformerState is what a transformer remembers of earlier tokens, with the
// scratch memory for the next ones.
type transformerState struct {
	*transformer
	pool *kernels.Pool

	// The caches have room for rows tokens, the first cached ones of which are
	// in use. They are the last of the pos tokens so far, without a gap.
	rows, cached, pos int
	caches            []cache // one for each layer

	hidden  []float32 // [tokens, dim]
	queries []float32 // [tokens, dim]
	workers []scratch

	// The work of a Run. Only run is a closure, so that it is allocated once.
	run       func(worker, workers int)
	x, y      []float32
	n         int // tokens
	block     int // tokens that a worker takes at a time
	step      int
	nextBlock atomic.Int64
}

// cache holds the keys and the values of one layer as [heads, rows, headDim].
type cache struct{ keys, values []float32 }

type scratch struct{ a, b, scores []float32 }

// stateSize has the lengths of the slices of a transformerState, in 64 bits
// because stateBytes computes them for any config.
type stateSize struct {
	rows          int64 // of a cache
	hidden, cache int64 // of each of two slices
	a, b, scores  int64 // of each worker
}

func newStateSize(dim, ffDim, context int, maxTokens, totalTokens int64) stateSize {
	d := int64(dim)
	rows := min(int64(context)-1+maxTokens, totalTokens)
	return stateSize{
		rows: rows, hidden: maxTokens * d, cache: rows * d,
		a: maxBlock * d, b: maxBlock * max(3*d, int64(ffDim)), scores: min(int64(context), rows),
	}
}

// total returns the length of all slices together.
func (s *stateSize) total(layers, threads int) int64 {
	return 2*s.hidden + 2*int64(layers)*s.cache + int64(threads)*(s.a+s.b+s.scores)
}

// newState makes a state for up to maxTokens tokens at a time and up to
// totalTokens in all.
func (t *transformer) newState(pool *kernels.Pool, maxTokens, totalTokens int) *transformerState {
	size := newStateSize(t.dim, t.ffDim, t.context, int64(maxTokens), int64(totalTokens))
	s := &transformerState{
		transformer: t, pool: pool, rows: int(size.rows),
		caches:  make([]cache, len(t.layers)),
		hidden:  make([]float32, size.hidden),
		queries: make([]float32, size.hidden),
		workers: make([]scratch, pool.Threads()),
	}
	for i := range s.caches {
		s.caches[i] = cache{make([]float32, size.cache), make([]float32, size.cache)}
	}
	for i := range s.workers {
		s.workers[i] = scratch{make([]float32, size.a), make([]float32, size.b), make([]float32, size.scores)}
	}
	s.run = s.work
	return s
}

func (s *transformerState) reset() { s.cached, s.pos = 0, 0 }

// forward computes y[n, outDim] from x[n, inDim], the next n tokens.
func (s *transformerState) forward(x, y []float32, n int) {
	if s.cached+n > s.rows {
		s.compact()
	}
	s.x, s.y, s.n = x, y, n
	// Share out short inputs too, in blocks of an even size.
	s.block = min((n+2*len(s.workers)-1)/(2*len(s.workers))*2, maxBlock)
	// Each step goes from one layer's attention to the next one's, because
	// attention is where a token needs others: their keys and values.
	for s.step = range len(s.layers) + 1 {
		s.nextBlock.Store(0)
		s.pool.Run(s.run)
	}
	s.x, s.y = nil, nil
	s.cached += n
	s.pos += n
}

// compact keeps only the tokens that the next one attends to.
func (s *transformerState) compact() {
	keep := min(s.context-1, s.cached)
	d := s.headDim
	for _, c := range s.caches {
		for _, m := range [2][]float32{c.keys, c.values} {
			for h := range s.heads {
				m := m[h*s.rows*d:][:s.cached*d]
				copy(m, m[(s.cached-keep)*d:])
			}
		}
	}
	s.cached = keep
}

func (s *transformerState) work(worker, _ int) {
	w := &s.workers[worker]
	for {
		hi := int(s.nextBlock.Add(int64(s.block)))
		lo := hi - s.block
		if lo >= s.n {
			return
		}
		s.tokens(w, lo, min(hi, s.n))
	}
}

// tokens computes the current step for the tokens [lo, hi).
func (s *transformerState) tokens(w *scratch, lo, hi int) {
	n, d := hi-lo, s.dim
	h := s.hidden[lo*d : hi*d]
	if s.step == 0 {
		kernels.MatMulF32Transpose(nil, s.x[lo*s.inDim:hi*s.inDim], n, s.in, h)
	} else {
		l := &s.layers[s.step-1]
		s.attend(w, &s.caches[s.step-1], lo, n)
		a, b := w.a[:n*d], w.b[:n*d]
		kernels.MatMulF32Transpose(nil, a, n, l.attnOut, b)
		kernels.Axpy(h, b, 1)

		b = w.b[:n*s.ffDim]
		l.norm2.apply(a, h)
		kernels.MatMulF32Transpose(nil, a, n, l.ff1, b)
		kernels.GELUInPlace(b)
		kernels.MatMulF32Transpose(nil, b, n, l.ff2, a)
		kernels.Axpy(h, a, 1)
	}
	if s.step == len(s.layers) {
		kernels.MatMulF32Transpose(nil, h, n, s.out, s.y[lo*s.outDim:hi*s.outDim])
		return
	}
	s.project(w, &s.layers[s.step], &s.caches[s.step], lo, n)
}

// project stores the queries, keys and values of n tokens from lo on.
func (s *transformerState) project(w *scratch, l *layer, c *cache, lo, n int) {
	d, hd := s.dim, s.headDim
	a, b := w.a[:n*d], w.b[:n*3*d]
	l.norm1.apply(a, s.hidden[lo*d:][:n*d])
	kernels.MatMulF32Transpose(nil, a, n, l.attnIn, b)
	for i := range n {
		token := b[i*3*d:][:3*d]
		kernels.ApplyRoPEInterleaved(token[:2*d], hd, s.pos+lo+i, s.maxPeriod)
		copy(s.queries[(lo+i)*d:], token[:d])
		for h := range s.heads {
			row := (h*s.rows + s.cached + lo + i) * hd
			copy(c.keys[row:], token[d+h*hd:][:hd])
			copy(c.values[row:], token[2*d+h*hd:][:hd])
		}
	}
}

// attend computes the attention of n tokens from lo on into w.a. A head's keys
// and values stay in the CPU cache for all of them.
func (s *transformerState) attend(w *scratch, c *cache, lo, n int) {
	d, hd := s.dim, s.headDim
	scale := float32(1 / math.Sqrt(float64(hd)))
	for h := range s.heads {
		keys, values := c.keys[h*s.rows*hd:][:s.rows*hd], c.values[h*s.rows*hd:][:s.rows*hd]
		for i := range n {
			end := s.cached + lo + i + 1
			kernels.CausalAttnHead(s.queries[(lo+i)*d+h*hd:][:hd], keys, values, w.a[i*d+h*hd:][:hd], w.scores,
				max(0, end-s.context), end, hd, scale)
		}
	}
}

func (l *norm) apply(dst, src []float32) {
	d := len(l.weight)
	for i := 0; i < len(src); i += d {
		kernels.LayerNorm(dst[i:][:d], src[i:][:d], l.weight, l.bias, normEps)
	}
}
