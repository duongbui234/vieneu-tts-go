package v3turbo

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"

	"github.com/duongbui234/vieneu-tts-go/internal/gguf"
)

const (
	configFile    = "config.json"
	tokenizerFile = "tokenizer.json"

	sampleRate   = 48_000
	numCodebooks = 16
)

// config is the part of the model's config.json that inference needs, with the
// names of the upstream model.
type config struct {
	ModelType       string `json:"model_type"`
	AudioSampleRate int    `json:"audio_sample_rate"`
	NumCodebooks    int    `json:"n_vq"`
	TextVocabSize   int    `json:"text_vocab_size"`
	AudioVocabSize  int    `json:"audio_vocab_size"`

	HiddenSize            int     `json:"hidden_size"`
	NumHiddenLayers       int     `json:"num_hidden_layers"`
	NumAttentionHeads     int     `json:"num_attention_heads"`
	NumKeyValueHeads      int     `json:"num_key_value_heads"`
	HeadDim               int     `json:"head_dim"`
	IntermediateSize      int     `json:"intermediate_size"`
	MaxPositionEmbeddings int     `json:"max_position_embeddings"`
	RopeTheta             float64 `json:"rope_theta"`
	RMSNormEps            float64 `json:"rms_norm_eps"`

	LocalNumHiddenLayers   int `json:"local_num_hidden_layers"`
	LocalNumAttentionHeads int `json:"local_num_attention_heads"`
	LocalIntermediateSize  int `json:"local_intermediate_size"`

	UseSpeakerEmbedding bool `json:"use_speaker_embedding"`
	SpeakerEmbeddingDim int  `json:"speaker_embedding_dim"`

	TextPromptStart int32 `json:"text_prompt_start_token_id"`
	TextPromptEnd   int32 `json:"text_prompt_end_token_id"`
	SpeechStart     int32 `json:"speech_generation_start_token_id"`
	SpeechEnd       int32 `json:"speech_generation_end_token_id"`
	AudioRefSlot    int32 `json:"audio_ref_slot_token_id"`
	DefaultStyle    int32 `json:"default_style_token_id"`
	// From the keys emotion_0_token_id, emotion_1_token_id and so on, and the
	// same for style.
	emotions, styles []int32

	// The model has none of these, but a config that asks for one must not be
	// taken for something else.
	RopeScaling         *ropeConfig `json:"rope_scaling"`
	RopeParameters      *ropeConfig `json:"rope_parameters"`
	PartialRotaryFactor *float64    `json:"partial_rotary_factor"`
	AttentionBias       bool        `json:"attention_bias"`
	MLPBias             bool        `json:"mlp_bias"`
	UseSlidingWindow    bool        `json:"use_sliding_window"`
	HiddenAct           string      `json:"hidden_act"`
}

type ropeConfig struct {
	RopeType  string   `json:"rope_type"`
	Type      string   `json:"type"` // the old name of RopeType
	RopeTheta *float64 `json:"rope_theta"`
}

// maxSize bounds every size in the config, far above the real ones.
const maxSize = 1 << 16

// maxState bounds the bytes that a model needs besides its weights, which is 27
// MiB for the real one. Without it, a small damaged file could ask for so much
// memory that the program dies.
const maxState = 256 << 20

// parseConfig reads the config of a model for a pool of so many threads.
func parseConfig(g *gguf.File, threads int) (*config, error) {
	raw, ok := g.EmbeddedFiles[configFile]
	if !ok {
		return nil, fmt.Errorf("the model file embeds no %s", configFile)
	}
	c := config{
		// A token that the file leaves out must not become token 0.
		TextPromptStart: -1, TextPromptEnd: -1, SpeechStart: -1, SpeechEnd: -1, AudioRefSlot: -1, DefaultStyle: -1,
		HiddenAct: "silu",
	}
	err := json.Unmarshal(raw, &c)
	if err == nil {
		err = c.readTokens(raw)
	}
	if err == nil {
		err = c.check(threads)
	}
	if err != nil {
		return nil, fmt.Errorf("%s: %w", configFile, err)
	}
	return &c, nil
}

// readTokens sets emotions and styles.
func (c *config) readTokens(raw []byte) error {
	var all map[string]json.RawMessage
	if err := json.Unmarshal(raw, &all); err != nil {
		return err
	}
	for name, ids := range map[string]*[]int32{"emotion": &c.emotions, "style": &c.styles} {
		for i := 0; ; i++ {
			key := fmt.Sprintf("%s_%d_token_id", name, i)
			raw, ok := all[key]
			if !ok {
				break
			}
			id := int32(-1)
			if err := json.Unmarshal(raw, &id); err != nil {
				return fmt.Errorf("%s: %w", key, err)
			}
			if err := c.checkToken(key, id); err != nil {
				return err
			}
			*ids = append(*ids, id)
		}
	}
	return nil
}

func (c *config) checkToken(name string, id int32) error {
	if id < 0 || int(id) >= c.TextVocabSize {
		return fmt.Errorf("%s is missing or not one of the %d text tokens", name, c.TextVocabSize)
	}
	return nil
}

// check accepts only what this package implements.
func (c *config) check(threads int) error {
	switch {
	case c.ModelType != "vieneu_v3":
		return fmt.Errorf("model_type is %q, want \"vieneu_v3\"", c.ModelType)
	case c.AudioSampleRate != sampleRate:
		return fmt.Errorf("audio_sample_rate is %d, want %d", c.AudioSampleRate, sampleRate)
	case c.NumCodebooks != numCodebooks:
		return fmt.Errorf("n_vq is %d, want %d", c.NumCodebooks, numCodebooks)
	case !c.UseSpeakerEmbedding:
		return fmt.Errorf("a model without use_speaker_embedding is not supported")
	}
	if c.HeadDim == 0 && c.NumAttentionHeads > 0 {
		c.HeadDim = c.HiddenSize / c.NumAttentionHeads
	}
	for _, s := range []struct {
		name  string
		value int
	}{
		{"text_vocab_size", c.TextVocabSize}, {"audio_vocab_size", c.AudioVocabSize},
		{"hidden_size", c.HiddenSize}, {"num_hidden_layers", c.NumHiddenLayers},
		{"num_attention_heads", c.NumAttentionHeads}, {"num_key_value_heads", c.NumKeyValueHeads},
		{"head_dim", c.HeadDim}, {"intermediate_size", c.IntermediateSize},
		{"max_position_embeddings", c.MaxPositionEmbeddings},
		{"local_num_hidden_layers", c.LocalNumHiddenLayers},
		{"local_num_attention_heads", c.LocalNumAttentionHeads},
		{"local_intermediate_size", c.LocalIntermediateSize},
		{"speaker_embedding_dim", c.SpeakerEmbeddingDim},
	} {
		if s.value < 1 || s.value > maxSize {
			return fmt.Errorf("%s is %d, want 1 to %d", s.name, s.value, maxSize)
		}
	}
	eps, theta := float32(c.RMSNormEps), c.RopeTheta
	switch {
	case c.NumAttentionHeads%c.NumKeyValueHeads != 0:
		return fmt.Errorf("num_key_value_heads %d does not divide num_attention_heads %d", c.NumKeyValueHeads, c.NumAttentionHeads)
	case c.HeadDim%2 != 0:
		return fmt.Errorf("head_dim %d is odd", c.HeadDim)
	case c.HiddenSize%c.LocalNumAttentionHeads != 0:
		return fmt.Errorf("local_num_attention_heads %d does not divide hidden_size %d", c.LocalNumAttentionHeads, c.HiddenSize)
	case !(theta > 0):
		return fmt.Errorf("rope_theta is %v", theta)
	case !(eps > 0) || math.IsInf(float64(eps), 0):
		return fmt.Errorf("rms_norm_eps is %v", c.RMSNormEps)
	case c.PartialRotaryFactor != nil && *c.PartialRotaryFactor != 1:
		return fmt.Errorf("partial_rotary_factor %v is not supported", *c.PartialRotaryFactor)
	case c.AttentionBias:
		return fmt.Errorf("attention_bias is not supported")
	case c.MLPBias:
		return fmt.Errorf("mlp_bias is not supported")
	case c.UseSlidingWindow:
		return fmt.Errorf("use_sliding_window is not supported")
	case c.HiddenAct != "silu":
		return fmt.Errorf("hidden_act %q is not supported", c.HiddenAct)
	}
	for name, r := range map[string]*ropeConfig{"rope_scaling": c.RopeScaling, "rope_parameters": c.RopeParameters} {
		if r == nil {
			continue
		}
		if kind := r.RopeType + r.Type; strings.ReplaceAll(kind, "default", "") != "" {
			return fmt.Errorf("%s: rope type %q is not supported", name, kind)
		}
		if r.RopeTheta != nil && *r.RopeTheta != theta {
			return fmt.Errorf("%s: rope_theta %v differs from the %v outside", name, *r.RopeTheta, theta)
		}
	}
	for _, t := range []struct {
		name string
		id   int32
	}{
		{"text_prompt_start_token_id", c.TextPromptStart}, {"text_prompt_end_token_id", c.TextPromptEnd},
		{"speech_generation_start_token_id", c.SpeechStart}, {"speech_generation_end_token_id", c.SpeechEnd},
		{"audio_ref_slot_token_id", c.AudioRefSlot}, {"default_style_token_id", c.DefaultStyle},
	} {
		if err := c.checkToken(t.name, t.id); err != nil {
			return err
		}
	}
	backbone, acoustic := c.backbone(), c.acoustic()
	if n := 4 * (backbone.stateSize(threads) + acoustic.stateSize(threads)); n > maxState {
		return fmt.Errorf("the dimensions, layers and positions need %.0f MiB besides the weights, want at most %d MiB",
			math.Ceil(n/(1<<20)), maxState>>20)
	}
	return nil
}

// backbone returns the shape of the semantic backbone, a Qwen3 model.
func (c *config) backbone() shape {
	return shape{
		numLayers: c.NumHiddenLayers, dim: c.HiddenSize,
		heads: c.NumAttentionHeads, kvHeads: c.NumKeyValueHeads, headDim: c.HeadDim,
		ffDim: c.IntermediateSize, maxPos: c.MaxPositionEmbeddings, maxTokens: maxBatch,
		theta: c.RopeTheta, eps: float32(c.RMSNormEps),
	}
}

// acoustic returns the shape of the acoustic decoder. It has no RoPE.
func (c *config) acoustic() shape {
	return shape{
		numLayers: c.LocalNumHiddenLayers, dim: c.HiddenSize,
		heads: c.LocalNumAttentionHeads, kvHeads: c.LocalNumAttentionHeads, headDim: c.HiddenSize / c.LocalNumAttentionHeads,
		ffDim: c.LocalIntermediateSize, maxPos: numSlots, maxTokens: 2,
		eps: float32(c.RMSNormEps),
	}
}
