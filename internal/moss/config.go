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

func parseConfig(g *gguf.File) (*config, error) {
	raw, ok := g.EmbeddedFiles[configFile]
	if !ok {
		return nil, fmt.Errorf("the model file embeds no %s", configFile)
	}
	var c config
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, fmt.Errorf("%s: %w", configFile, err)
	}
	if err := c.check(); err != nil {
		return nil, fmt.Errorf("%s: %w", configFile, err)
	}
	return &c, nil
}

// check accepts only what this package implements.
func (c *config) check() error {
	q := c.QuantizerKwargs
	if err := checkSizes([]size{
		{"sampling_rate", c.SamplingRate}, {"downsample_rate", c.DownsampleRate},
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

	samples := c.DownsampleRate * channels // for each frame
	tokens, dim, err := c.resolve(c.EncoderKwargs, samples, 1, true)
	if err != nil {
		return fmt.Errorf("encoder_kwargs: %w", err)
	}
	if tokens != 1 || dim != q.InputDim {
		return fmt.Errorf("the encoder makes %d tokens of dimension %d from a frame, want 1 of %d", tokens, dim, q.InputDim)
	}
	tokens, dim, err = c.resolve(c.DecoderKwargs, 1, q.OutputDim, false)
	if err != nil {
		return fmt.Errorf("decoder_kwargs: %w", err)
	}
	if tokens != samples || dim != 1 {
		return fmt.Errorf("the decoder makes %d tokens of dimension %d from a frame, want %d of 1", tokens, dim, samples)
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
