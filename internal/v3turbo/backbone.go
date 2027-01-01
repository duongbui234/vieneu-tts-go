package v3turbo

import (
	"fmt"
	"math"
	"slices"
	"sync/atomic"

	"github.com/duongbui234/vieneu-tts-go/internal/gguf"
	"github.com/duongbui234/vieneu-tts-go/internal/kernels"
)

const (
	tensorPrefix = "model_weights/"

	// maxBatch is the number of rows of a prompt that go through the backbone at
	// a time.
	maxBatch = 64
	// attnBlock is the number of tokens of a head that a worker takes at a time.
	attnBlock = 16
	// minParallelWork is the number of multiply-adds from which the attention
	// uses the pool, as in package kernels.
	minParallelWork = 1 << 16
)

// loader reads tensors until the first error, after which it returns nil.
type loader struct {
	file *gguf.File
	err  error
}

func (l *loader) tensor(name string, shape ...int) *gguf.Tensor {
	if l.err != nil {
		return nil
	}
	name = tensorPrefix + name
	t := l.file.Tensors[name]
	if t == nil {
		l.err = fmt.Errorf("the model file has no tensor %q", name)
		return nil
	}
	if !slices.Equal(t.Shape, shape) {
		l.err = fmt.Errorf("tensor %q has shape %v, want %v", name, t.Shape, shape)
		return nil
	}
	return t
}

// values reads a tensor as float32.
func (l *loader) values(name string, shape ...int) []float32 {
	return l.decode(l.tensor(name, shape...))
}

func (l *loader) decode(t *gguf.Tensor) []float32 {
	if l.err != nil {
		return nil
	}
	data, err := t.ToF32Slice()
	if err != nil {
		l.err = err
		return nil
	}
	l.checkFinite(t, data)
	return data
}

func (l *loader) checkFinite(t *gguf.Tensor, data []float32) {
	for i, v := range data {
		if v-v != 0 {
			l.err = fmt.Errorf("tensor %q has the value %v at index %d", t.Name, v, i)
			return
		}
	}
}

// matrix has its weights in Q8_0 or, if q8 is nil, in float32.
type matrix struct {
	q8  *gguf.Q8Matrix
	f32 *gguf.F32Matrix
}

type part struct {
	name string
	rows int
}

// matrix reads matrices that take the same input as one, in which they lie on
// top of each other. One product instead of several then needs the pool once.
func (l *loader) matrix(cols int, parts ...part) matrix {
	rows := 0
	tensors := make([]*gguf.Tensor, len(parts))
	for i, p := range parts {
		tensors[i] = l.tensor(p.name+".weight", p.rows, cols)
		rows += p.rows
	}
	if l.err != nil {
		return matrix{}
	}
	if slices.ContainsFunc(tensors, func(t *gguf.Tensor) bool { return t.GGMLType != gguf.TypeQ8_0 }) {
		m := &gguf.F32Matrix{Rows: rows, Cols: cols}
		for _, t := range tensors {
			m.Data = join(m.Data, l.decode(t), rows*cols)
		}
		return matrix{f32: m}
	}
	m := &gguf.Q8Matrix{Rows: rows, Cols: cols, Blocks: cols / 32}
	for _, t := range tensors {
		q, err := t.ToQ8Matrix()
		if err != nil {
			l.err = err
			return matrix{}
		}
		l.checkFinite(t, q.Scales)
		m.Scales = join(m.Scales, q.Scales, rows*m.Blocks)
		m.Qs = join(m.Qs, q.Qs, rows*m.Blocks)
	}
	return matrix{q8: m}
}

// join appends the next part of what will have size values, without a copy if it
// is the only one.
func join[T any](dst, next []T, size int) []T {
	if len(dst) == 0 && len(next) == size {
		return next
	}
	return append(slices.Grow(dst, size-len(dst)), next...)
}

// mul computes y[n, rows] = x[n, cols] * w^T.
func (w *matrix) mul(pool *kernels.Pool, x []float32, n int, y []float32) {
	if w.q8 != nil {
		kernels.MatMulQ8F32Transpose(pool, x, n, w.q8, y)
	} else {
		kernels.MatMulF32Transpose(pool, x, n, w.f32, y)
	}
}

// embedding has a row for each token or code, and is also the output layer that
// computes their logits. It is in float32, as the model files have it in F16 or
// BF16, which no kernel takes.
type embedding struct{ *gguf.F32Matrix }

func (l *loader) embedding(name string, rows, dim int) embedding {
	return embedding{&gguf.F32Matrix{Rows: rows, Cols: dim, Data: l.values(name+".weight", rows, dim)}}
}

func (e embedding) row(i int32) []float32 { return e.Data[int(i)*e.Cols:][:e.Cols] }

// shape has the sizes of a transformer.
type shape struct {
	numLayers, dim, heads, kvHeads, headDim, ffDim int
	maxPos, maxTokens                              int     // in all and at a time
	theta                                          float64 // of RoPE, which is left out if it is 0
	eps                                            float32
}

// kvDim is the size of the keys of a token, and of its values.
func (s *shape) kvDim() int { return s.kvHeads * s.headDim }

// attnDim is the size of the queries of a token.
func (s *shape) attnDim() int { return s.heads * s.headDim }

// scratchDims returns the sizes for each token of the two scratch buffers.
func (s *shape) scratchDims() (a, b int) {
	return max(s.dim, s.attnDim()), max(s.dim, s.attnDim()+2*s.kvDim(), 2*s.ffDim)
}

// stateSize returns the number of values that a transformer holds besides its
// weights. It is a float64 because it can be huge for a damaged file.
func (s *shape) stateSize(threads int) float64 {
	a, b := s.scratchDims()
	caches := 2 * float64(s.numLayers) * float64(s.kvDim()) * float64(s.maxPos)
	return caches + float64(s.maxTokens)*float64(a+b) + float64(threads)*float64(s.maxPos)
}

// transformer is the causal transformer of Qwen3, with RMS norms, normalized
// queries and keys, and SwiGLU, and what it remembers of the tokens so far. The
// backbone and the acoustic decoder both are one.
type transformer struct {
	shape
	pool   *kernels.Pool
	layers []layer
	norm   []float32

	pos    int // tokens in the caches
	caches []cache
	a, b   []float32   // scratch for maxTokens tokens
	scores [][]float32 // scratch for each worker

	// The attention that the workers compute. Only run is a closure, so that it
	// is allocated once.
	run    func(worker, workers int)
	cache  *cache
	from   int // the first token, counted from pos on
	n      int // tokens
	blocks int // for each head
	next   atomic.Int64
}

// layer computes x += out(attention(qkv(attnNorm(x)))) and then
// x += down(silu(gate(y)) * up(y)) with y = ffnNorm(x).
type layer struct {
	attnNorm, qNorm, kNorm, ffnNorm []float32
	qkv, out, gateUp, down          matrix
}

// layerNames has the names of the tensors of a layer, of which qkv can be one or
// three.
type layerNames struct {
	attnNorm     string
	qkv          []string
	qNorm, kNorm string
	out, ffnNorm string
	gate, up     string
	down         string
}

var backboneNames = layerNames{
	"input_layernorm", []string{"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"},
	"self_attn.q_norm", "self_attn.k_norm", "self_attn.o_proj", "post_attention_layernorm",
	"mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
}

// cache holds the keys and the values of a layer as [kvHeads, maxPos, headDim].
type cache struct{ keys, values []float32 }

func (l *loader) transformer(name string, s shape, names *layerNames, pool *kernels.Pool) *transformer {
	t := &transformer{shape: s, pool: pool, norm: l.values(name+".norm.weight", s.dim)}
	for i := 0; i < s.numLayers && l.err == nil; i++ {
		p := fmt.Sprintf("%s.layers.%d.", name, i)
		qkv := []part{{p + names.qkv[0], s.attnDim() + 2*s.kvDim()}}
		if len(names.qkv) == 3 {
			qkv = []part{{p + names.qkv[0], s.attnDim()}, {p + names.qkv[1], s.kvDim()}, {p + names.qkv[2], s.kvDim()}}
		}
		t.layers = append(t.layers, layer{
			attnNorm: l.values(p+names.attnNorm+".weight", s.dim),
			qNorm:    l.values(p+names.qNorm+".weight", s.headDim),
			kNorm:    l.values(p+names.kNorm+".weight", s.headDim),
			ffnNorm:  l.values(p+names.ffnNorm+".weight", s.dim),
			qkv:      l.matrix(s.dim, qkv...),
			out:      l.matrix(s.attnDim(), part{p + names.out, s.dim}),
			gateUp:   l.matrix(s.dim, part{p + names.gate, s.ffDim}, part{p + names.up, s.ffDim}),
			down:     l.matrix(s.ffDim, part{p + names.down, s.dim}),
		})
	}
	if l.err != nil {
		return nil
	}
	t.caches = make([]cache, s.numLayers)
	for i := range t.caches {
		t.caches[i] = cache{make([]float32, s.kvDim()*s.maxPos), make([]float32, s.kvDim()*s.maxPos)}
	}
	a, b := s.scratchDims()
	t.a, t.b = make([]float32, s.maxTokens*a), make([]float32, s.maxTokens*b)
	t.scores = make([][]float32, pool.Threads())
	for i := range t.scores {
		t.scores[i] = make([]float32, s.maxPos)
	}
	t.run = t.attend
	return t
}

// forward takes the next tokens, x[n, dim] with n up to maxTokens, and returns
// the results for the last need of them, which are in x until it is used again.
func (t *transformer) forward(x []float32, need int) []float32 {
	d, n := t.dim, len(x)/t.dim
	for i := range t.layers {
		l := &t.layers[i]
		a, b := t.a[:n*d], t.b[:n*(t.attnDim()+2*t.kvDim())]
		rmsNorms(a, x, l.attnNorm, t.eps)
		l.qkv.mul(t.pool, a, n, b)
		t.cache = &t.caches[i]
		t.remember(l, b, n)

		m := n // tokens that still matter
		if i == len(t.layers)-1 {
			m = need
			x = x[(n-m)*d:]
		}
		if m == 0 {
			break
		}
		t.attendAll(n-m, m)
		b = t.b[:m*d]
		l.out.mul(t.pool, t.a[:m*t.attnDim()], m, b)
		kernels.Axpy(x, b, 1)

		a, b = t.a[:m*d], t.b[:m*2*t.ffDim]
		rmsNorms(a, x, l.ffnNorm, t.eps)
		l.gateUp.mul(t.pool, a, m, b)
		for j := range m {
			gate, up := b[2*j*t.ffDim:][:t.ffDim], b[(2*j+1)*t.ffDim:][:t.ffDim]
			kernels.SiLUMulInPlace(gate, up)
			copy(b[j*t.ffDim:], gate)
		}
		l.down.mul(t.pool, b[:m*t.ffDim], m, a)
		kernels.Axpy(x, a, 1)
	}
	t.pos += n
	rmsNorms(x, x, t.norm, t.eps)
	return x
}

func rmsNorms(dst, x, weight []float32, eps float32) {
	d := len(weight)
	for i := 0; i < len(x); i += d {
		kernels.RMSNorm(dst[i:][:d], x[i:][:d], weight, eps)
	}
}

// remember normalizes and rotates the queries and the keys of n tokens in qkv,
// and puts the keys and the values into the cache.
func (t *transformer) remember(l *layer, qkv []float32, n int) {
	hd, width := t.headDim, t.attnDim()+2*t.kvDim()
	for i := range n {
		token := qkv[i*width:][:width]
		toRotate := token[:t.attnDim()+t.kvDim()]
		rmsNorms(token[:t.attnDim()], token[:t.attnDim()], l.qNorm, t.eps)
		rmsNorms(toRotate[t.attnDim():], toRotate[t.attnDim():], l.kNorm, t.eps)
		if t.theta != 0 {
			kernels.ApplyRoPEHalfSplit(toRotate, hd, t.pos+i, t.theta)
		}
		for h := range t.kvHeads {
			at := (h*t.maxPos + t.pos + i) * hd
			copy(t.cache.keys[at:], token[t.attnDim()+h*hd:][:hd])
			copy(t.cache.values[at:], token[t.attnDim()+t.kvDim()+h*hd:][:hd])
		}
	}
}

// attendAll computes the attention of n of the new tokens, from being the first
// one, into t.a.
func (t *transformer) attendAll(from, n int) {
	t.from, t.n, t.blocks = from, n, (n+attnBlock-1)/attnBlock
	t.next.Store(0)
	if 2*n*t.attnDim()*(t.pos+from+n) < minParallelWork {
		t.attend(0, 1)
	} else {
		t.pool.Run(t.run)
	}
}

func (t *transformer) attend(worker, _ int) {
	hd, width := t.headDim, t.attnDim()+2*t.kvDim()
	scale := float32(1 / math.Sqrt(float64(hd)))
	for {
		u := int(t.next.Add(1)) - 1
		if u >= t.heads*t.blocks {
			return
		}
		h, lo := u/t.blocks, u%t.blocks*attnBlock
		size := t.maxPos * hd
		at := h / (t.heads / t.kvHeads) * size
		keys, values := t.cache.keys[at:][:size], t.cache.values[at:][:size]
		for i := lo; i < min(lo+attnBlock, t.n); i++ {
			query := t.b[(t.from+i)*width+h*hd:][:hd]
			kernels.CausalAttnHead(query, keys, values, t.a[i*t.attnDim()+h*hd:][:hd], t.scores[worker], 0, t.pos+t.from+i+1, hd, scale)
		}
	}
}
