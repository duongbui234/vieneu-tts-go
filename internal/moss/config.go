package moss

import (
	"encoding/json"
	"fmt"
	"math"

	"github.com/duongbui234/vieneu-tts-go/internal/gguf"
)

const (
	configFile = "speech_tokenizer/config.json"

	// Values of module_type.
	patchModule       = "PatchedPretransform"
	transformerModule = "Transformer"
)

// config is the part of the codec's config.json that inference needs, with the
// names of the upstream model.
type config struct {
	SamplingRate            int             `json:"sampling_rate"`
	DownsampleRate          int             `json:"downsample_rate"`
	NumberChannels          int             `json:"number_channels"`
	EnableChannelInterleave bool            `json:"enable_channel_interleave"`
	EncoderKwargs           []moduleConfig  `json:"encoder_kwargs"`
	DecoderKwargs           []moduleConfig  `json:"decoder_kwargs"`
	QuantizerKwargs         quantizerConfig `json:"quantizer_kwargs"`
}

type moduleConfig struct {
	ModuleType string `json:"module_type"`

	PatchSize int `json:"patch_size"` // of a patchModule

	// The rest describes a transformerModule.
	InputDimension      int     `json:"input_dimension"`
	OutputDimension     int     `json:"output_dimension"`
	DModel              int     `json:"d_model"`
	NumHeads            int     `json:"num_heads"`
	NumLayers           int     `json:"num_layers"`
	DimFeedforward      int     `json:"dim_feedforward"`
	Causal              bool    `json:"causal"`
	ContextDuration     float64 `json:"context_duration"` // seconds
	Norm                string  `json:"norm"`
	PositionalEmbedding string  `json:"positional_embedding"`
	MaxPeriod           float64 `json:"max_period"`
	Gating              string  `json:"gating"`
	LayerScale          float64 `json:"layer_scale"`

	// Derived by resolve.
	tokens  int // for each frame, at the input
	dim     int // of an input token
	context int // ContextDuration in tokens
}

type quantizerConfig struct {
	InputDim      int    `json:"input_dim"`
	RVQDim        int    `json:"rvq_dim"`
	OutputDim     int    `json:"output_dim"`
	NumQuantizers int    `json:"num_quantizers"`
	CodebookSize  int    `json:"codebook_size"`
	CodebookDim   int    `json:"codebook_dim"`
	QuantizerType string `json:"quantizer_type"`
}

// maxSize bounds every number in the config, far above the real ones, so that
// products of two or three of them cannot overflow.
const maxSize = 1 << 16

// maxState bounds the bytes that a stream through the encoder or the decoder
// needs, which is 43 MiB for the real ones. Without it, a small damaged file
// could ask for so much memory that the program dies.
const maxState = 256 << 20

// parseConfig reads the config of a codec for a pool of so many threads.
func parseConfig(g *gguf.File, threads int) (*config, error) {
	raw, ok := g.EmbeddedFiles[configFile]
	if !ok {
		return nil, fmt.Errorf("the model file embeds no %s", configFile)
	}
	var c config
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, fmt.Errorf("%s: %w", configFile, err)
	}
	if err := c.check(threads); err != nil {
		return nil, fmt.Errorf("%s: %w", configFile, err)
	}
	return &c, nil
}

// check accepts only what this package implements.
func (c *config) check(threads int) error {
	if c.SamplingRate != sampleRate {
		return fmt.Errorf("sampling_rate is %d, want %d", c.SamplingRate, sampleRate)
	}
	q := c.QuantizerKwargs
	if err := checkSizes([]size{
		{"downsample_rate", c.DownsampleRate},
		{"input_dim", q.InputDim}, {"rvq_dim", q.RVQDim}, {"output_dim", q.OutputDim},
		{"codebook_size", q.CodebookSize}, {"codebook_dim", q.CodebookDim},
	}); err != nil {
		return err
	}
	switch {
	case c.NumberChannels != channels || !c.EnableChannelInterleave:
		return fmt.Errorf("number_channels %d with enable_channel_interleave %v is not supported", c.NumberChannels, c.EnableChannelInterleave)
	case q.QuantizerType != "rlfq":
		return fmt.Errorf("quantizer_type %q is not supported", q.QuantizerType)
	case q.NumQuantizers != numCodebooks:
		return fmt.Errorf("num_quantizers is %d, want %d", q.NumQuantizers, numCodebooks)
	case q.RVQDim == q.InputDim || q.RVQDim == q.OutputDim || q.RVQDim == q.CodebookDim:
		// Upstream then leaves out the projections between them.
		return fmt.Errorf("rvq_dim %d equal to input_dim, output_dim or codebook_dim is not supported", q.RVQDim)
	}

	quant := quantizer{size: q.CodebookSize, dim: q.CodebookDim, rvqDim: q.RVQDim} // for its sizes
	samples := c.DownsampleRate * channels                                         // for each frame
	tokens, dim, err := c.resolve(c.EncoderKwargs, samples, 1, true)
	if err != nil {
		return fmt.Errorf("encoder_kwargs: %w", err)
	}
	if tokens != 1 || dim != q.InputDim {
		return fmt.Errorf("the encoder makes %d tokens of dimension %d from a frame, want 1 of %d", tokens, dim, q.InputDim)
	}
	if err := checkState(c.EncoderKwargs, quant.encodeScratch(maxFrames), threads); err != nil {
		return fmt.Errorf("encoder_kwargs: %w", err)
	}
	tokens, dim, err = c.resolve(c.DecoderKwargs, 1, q.OutputDim, false)
	if err != nil {
		return fmt.Errorf("decoder_kwargs: %w", err)
	}
	if tokens != samples || dim != 1 {
		return fmt.Errorf("the decoder makes %d tokens of dimension %d from a frame, want %d of 1", tokens, dim, samples)
	}
	if err := checkState(c.DecoderKwargs, quant.decodeScratch(maxFrames), threads); err != nil {
		return fmt.Errorf("decoder_kwargs: %w", err)
	}
	return nil
}

// resolve checks a chain of modules and sets their derived fields. It starts
// with the given number of tokens for each frame and their dimension, and
// returns both for the output.
func (c *config) resolve(modules []moduleConfig, tokens, dim int, encoder bool) (int, int, error) {
	for i := range modules {
		m := &modules[i]
		m.tokens, m.dim = tokens, dim
		switch m.ModuleType {
		case patchModule:
			if err := checkSizes([]size{{"patch_size", m.PatchSize}}); err != nil {
				return 0, 0, fmt.Errorf("module %d: %w", i, err)
			}
			from, to := &tokens, &dim
			if !encoder {
				from, to = to, from
			}
			if *from%m.PatchSize != 0 {
				return 0, 0, fmt.Errorf("module %d: patch_size %d does not divide %d", i, m.PatchSize, *from)
			}
			*from /= m.PatchSize
			*to *= m.PatchSize
		case transformerModule:
			rate := float64(c.SamplingRate) / float64(c.DownsampleRate) * float64(tokens)
			if err := m.checkTransformer(rate); err != nil {
				return 0, 0, fmt.Errorf("module %d: %w", i, err)
			}
			dim = m.OutputDimension
		default:
			return 0, 0, fmt.Errorf("module %d: module_type %q is not supported", i, m.ModuleType)
		}
		if tokens > 2*maxSize || dim > maxSize {
			return 0, 0, fmt.Errorf("module %d makes %d tokens of dimension %d, which is too much", i, tokens, dim)
		}
	}
	return tokens, dim, nil
}

// values returns the most values that a resolved module takes or makes for a
// frame.
func (m *moduleConfig) values() int64 {
	if m.ModuleType == transformerModule {
		return int64(m.tokens) * int64(max(m.dim, m.OutputDimension))
	}
	return int64(m.tokens) * int64(m.dim)
}

func checkState(modules []moduleConfig, scratch, threads int) error {
	if n := stateBytes(modules, scratch, threads); n > maxState {
		return fmt.Errorf("the dimensions, layers and context windows need %d MiB or more for each stream with %d threads, want at most %d MiB",
			(n+1<<20-1)>>20, threads, maxState>>20)
	}
	return nil
}

// stateBytes returns the size of the state that a stack of resolved modules
// makes for a long stream, with the values that the quantizer needs as scratch.
// It stops counting above maxState, so that the sum cannot overflow.
func stateBytes(modules []moduleConfig, scratch, threads int) int64 {
	var widest, bytes int64
	total := int64(scratch)
	for i := range modules {
		m := &modules[i]
		widest = max(widest, m.values())
		if m.ModuleType == transformerModule {
			n := int64(m.tokens)
			size := newStateSize(m.DModel, m.DimFeedforward, m.context, maxFrames*n, unlimited*n)
			total += size.total(m.NumLayers, threads)
		}
		if bytes = 4 * (total + 2*maxFrames*widest); bytes > maxState {
			break
		}
	}
	return bytes
}

// checkTransformer also sets the context for the given tokens per second.
func (m *moduleConfig) checkTransformer(rate float64) error {
	if err := checkSizes([]size{
		{"output_dimension", m.OutputDimension}, {"d_model", m.DModel}, {"num_heads", m.NumHeads},
		{"num_layers", m.NumLayers}, {"dim_feedforward", m.DimFeedforward},
	}); err != nil {
		return err
	}
	context := math.Round(rate * m.ContextDuration)
	switch {
	case m.InputDimension != m.dim:
		return fmt.Errorf("input_dimension is %d, but the input has dimension %d", m.InputDimension, m.dim)
	case m.DModel%(2*m.NumHeads) != 0:
		return fmt.Errorf("num_heads %d does not split d_model %d into even parts", m.NumHeads, m.DModel)
	case !m.Causal:
		return fmt.Errorf("a transformer that is not causal is not supported")
	case m.Norm != "layer_norm":
		return fmt.Errorf("norm %q is not supported", m.Norm)
	case m.Gating != "none":
		return fmt.Errorf("gating %q is not supported", m.Gating)
	case m.PositionalEmbedding != "rope":
		return fmt.Errorf("positional_embedding %q is not supported", m.PositionalEmbedding)
	case !(m.LayerScale > 0): // upstream then has no layer scale
		return fmt.Errorf("layer_scale %v is not supported", m.LayerScale)
	case !(m.MaxPeriod > 0):
		return fmt.Errorf("max_period is %v", m.MaxPeriod)
	case !(context >= 1 && context <= maxSize):
		return fmt.Errorf("context_duration %v gives a window of %v tokens", m.ContextDuration, context)
	}
	m.context = int(context)
	return nil
}

type size struct {
	name  string
	value int
}

func checkSizes(sizes []size) error {
	for _, s := range sizes {
		if s.value < 1 || s.value > maxSize {
			return fmt.Errorf("%s is %d, want 1 to %d", s.name, s.value, maxSize)
		}
	}
	return nil
}
