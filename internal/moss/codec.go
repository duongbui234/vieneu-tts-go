// Package moss is the MOSS-Audio-Tokenizer-Nano codec: 48 kHz speech to and from
// 12.5 frames per second of 16 codes each. It follows the upstream modeling code
// (see NOTICE) and reads the weights from the GGUF file of the TTS model.
package moss

import (
	"fmt"
	"slices"

	"github.com/duongbui234/vieneu-tts-go/internal/gguf"
	"github.com/duongbui234/vieneu-tts-go/internal/kernels"
)

const (
	sampleRate   = 48_000
	numCodebooks = 16
	// The codec works on two interleaved channels, which its callers never see.
	channels         = 2
	maxEncodeSamples = 384_000 // 8 s
)

// Codec decodes and encodes speech. It does not change after Load, so any
// number of goroutines can use it.
type Codec struct {
	pool                       *kernels.Pool
	sampleRate, downsampleRate int
	quant                      *quantizer
	encoder, decoder           *stack
}

// Load reads the codec from a model file, which may be freed afterwards. The
// codec computes on pool, which can be nil and must stay open.
func Load(g *gguf.File, pool *kernels.Pool) (*Codec, error) {
	cfg, err := parseConfig(g, pool.Threads())
	if err != nil {
		return nil, fmt.Errorf("moss: %w", err)
	}
	l := &loader{file: g}
	c := &Codec{
		pool:           pool,
		sampleRate:     cfg.SamplingRate,
		downsampleRate: cfg.DownsampleRate,
		quant:          l.quantizer(cfg.QuantizerKwargs),
		encoder:        l.stack("encoder", cfg.EncoderKwargs, true),
		decoder:        l.stack("decoder", cfg.DecoderKwargs, false),
	}
	if l.err != nil {
		return nil, fmt.Errorf("moss: %w", l.err)
	}
	return c, nil
}

// SampleRate returns the sample rate of the audio, 48000.
func (c *Codec) SampleRate() int { return c.sampleRate }

// DownsampleRate returns the number of samples in a frame, 3840.
func (c *Codec) DownsampleRate() int { return c.downsampleRate }

// CodebookSize returns the number of codes in each codebook.
func (c *Codec) CodebookSize() int { return c.quant.size }

const tensorPrefix = "speech_tokenizer_weights/"

// loader reads tensors until the first error, after which it returns nil.
type loader struct {
	file *gguf.File
	err  error
}

func (l *loader) tensor(name string, shape ...int) []float32 {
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
	data, err := t.ToF32Slice()
	if err != nil {
		l.err = err
		return nil
	}
	for i, v := range data {
		if v-v != 0 {
			l.err = fmt.Errorf("tensor %q has the value %v at index %d", name, v, i)
			return nil
		}
	}
	return data
}

func (l *loader) matrix(name string, rows, cols int) *gguf.F32Matrix {
	return &gguf.F32Matrix{Rows: rows, Cols: cols, Data: l.tensor(name, rows, cols)}
}

func newMatrix(rows, cols int) *gguf.F32Matrix {
	return &gguf.F32Matrix{Rows: rows, Cols: cols, Data: make([]float32, rows*cols)}
}

// stack is the encoder or the decoder: a chain of transformers and changes of
// the patch size.
type stack struct {
	modules []module
	values  int // the most that lie between two modules for a frame
}

type module struct {
	tokens, dim int          // of the input, the tokens for each frame
	transformer *transformer // or nil, and then
	repatch     func(dst, src []float32, dim, size int)
	channelDim  int // without the patches
	patchSize   int
}

func (l *loader) stack(name string, modules []moduleConfig, encoder bool) *stack {
	s := &stack{}
	for i := range modules {
		cfg := &modules[i]
		m := module{tokens: cfg.tokens, dim: cfg.dim}
		s.values = max(s.values, int(cfg.values()))
		switch {
		case cfg.ModuleType == transformerModule:
			m.transformer = l.transformer(fmt.Sprintf("%s.%d", name, i), cfg)
		case encoder:
			m.repatch, m.channelDim, m.patchSize = patch, m.dim, cfg.PatchSize
		default:
			m.repatch, m.channelDim, m.patchSize = unpatch, m.dim/cfg.PatchSize, cfg.PatchSize
		}
		s.modules = append(s.modules, m)
	}
	return s
}

// stackState runs a stack on one stream of frames.
type stackState struct {
	*stack
	states  []*transformerState // nil where the module is not a transformer
	in, out []float32           // change places after each module
}

// newState makes a state for a stream of up to frames frames.
func (s *stack) newState(pool *kernels.Pool, frames int) *stackState {
	n := min(frames, maxFrames)
	st := &stackState{
		stack:  s,
		states: make([]*transformerState, len(s.modules)),
		in:     make([]float32, n*s.values),
		out:    make([]float32, n*s.values),
	}
	for i, m := range s.modules {
		if m.transformer != nil {
			st.states[i] = m.transformer.newState(pool, n*m.tokens, frames*m.tokens)
		}
	}
	return st
}

func (s *stackState) reset() {
	for _, t := range s.states {
		if t != nil {
			t.reset()
		}
	}
}

// forward runs the next frames, at most maxFrames, whose values the caller has
// put into s.in. The result is in s.in again until the next call.
func (s *stackState) forward(frames int) {
	for i := range s.modules {
		m := &s.modules[i]
		n := frames * m.tokens
		if t := s.states[i]; t != nil {
			t.forward(s.in[:n*t.inDim], s.out[:n*t.outDim], n)
		} else {
			values := n * m.dim
			m.repatch(s.out[:values], s.in[:values], m.channelDim, m.patchSize)
		}
		s.in, s.out = s.out, s.in
	}
}

// DecodeFull returns the audio of a whole utterance, DownsampleRate samples for
// each frame. It fails if a code is not in the codebook.
func (c *Codec) DecodeFull(codes [][16]int32) ([]float32, error) {
	return c.newStreamDecoder(len(codes)).DecodeChunk(codes)
}

// StreamDecoder decodes an utterance piece by piece, with the result of DecodeFull
// but for rounding. It is for one goroutine at a time.
type StreamDecoder struct {
	c       *Codec
	state   *stackState
	scratch []float32
}

// NewStreamDecoder returns a decoder at the start of an utterance. It holds
// about 40 MB, so callers should keep it and call Reset.
func (c *Codec) NewStreamDecoder() *StreamDecoder {
	return c.newStreamDecoder(unlimited)
}

// unlimited is a number of frames that fills any context window.
const unlimited = maxSize + maxFrames

// newStreamDecoder makes a decoder for up to frames frames.
func (c *Codec) newStreamDecoder(frames int) *StreamDecoder {
	scratch := make([]float32, c.quant.decodeScratch(min(frames, maxFrames)))
	return &StreamDecoder{c, c.decoder.newState(c.pool, frames), scratch}
}

// DecodeChunk returns the audio of the next frames, any number of them. It
// fails if a code is not in the codebook, and then ignores the whole chunk.
func (sd *StreamDecoder) DecodeChunk(codes [][16]int32) ([]float32, error) {
	size := int32(sd.c.quant.size)
	for i := range codes {
		for j, v := range codes[i] {
			if v < 0 || v >= size {
				return nil, fmt.Errorf("moss: code %d of frame %d is %d, want 0 to %d", j, i, v, size-1)
			}
		}
	}
	audio := make([]float32, len(codes)*sd.c.downsampleRate)
	for out := audio; len(codes) > 0; {
		n := min(len(codes), maxFrames)
		sd.c.quant.decode(sd.c.pool, codes[:n], sd.state.in[:n*sd.c.quant.out.w.Rows], sd.scratch)
		sd.state.forward(n)
		mono := out[:n*sd.c.downsampleRate]
		for i := range mono {
			mono[i] = (sd.state.in[2*i] + sd.state.in[2*i+1]) / 2
		}
		out, codes = out[len(mono):], codes[n:]
	}
	return audio, nil
}

// Reset goes back to the start of an utterance.
func (sd *StreamDecoder) Reset() { sd.state.reset() }

// Encode returns the codes of 48 kHz mono audio, a frame for each DownsampleRate
// samples or part of them. It ignores what follows the first 8 s (384,000
// samples), and fails if a sample is not finite.
func (c *Codec) Encode(samples48k []float32) ([][16]int32, error) {
	samples := samples48k[:min(len(samples48k), maxEncodeSamples)]
	for i, v := range samples {
		if v-v != 0 {
			return nil, fmt.Errorf("moss: sample %d is %v", i, v)
		}
	}
	codes := make([][16]int32, (len(samples)+c.downsampleRate-1)/c.downsampleRate)
	state := c.encoder.newState(c.pool, len(codes))
	for rest := codes; len(rest) > 0; {
		n := min(len(rest), maxFrames)
		in := state.in[:n*c.downsampleRate*channels]
		clear(in) // the last frame can be incomplete
		k := min(len(samples), n*c.downsampleRate)
		for i, v := range samples[:k] {
			in[2*i], in[2*i+1] = v, v
		}
		state.forward(n)
		c.quant.encode(c.pool, state.in[:n*c.quant.in.w.Cols], rest[:n])
		samples, rest = samples[k:], rest[n:]
	}
	return codes, nil
}
