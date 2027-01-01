package vieneu

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"hash/crc32"
	"log/slog"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime/debug"
	"slices"
	"strings"
	"sync"
	"testing"
)

// The tests without the real model use a tiny one with random weights, which runs
// through all the real code. It makes noise, and rarely ends before it has to.

var le = binary.LittleEndian

func ggufString(s string) []byte { return append(le.AppendUint64(nil, uint64(len(s))), s...) }

// ggufArray encodes n elements that body has already.
func ggufArray(elem uint32, n int, body []byte) []byte {
	b := le.AppendUint32(nil, elem)
	return append(le.AppendUint64(b, uint64(n)), body...)
}

// tinySizes are those of a model file that an engine depends on.
type tinySizes struct{ positions, audioVocab, codebook, embedding, frame int }

// realSizes are those of the real model.
var realSizes = tinySizes{positions: 1024, audioVocab: codebookSize, codebook: codebookSize, embedding: embeddingSize, frame: frameSamples}

// tinyGGUF writes a model file.
func tinyGGUF(sizes tinySizes) []byte {
	tokenizer, err := os.ReadFile(filepath.Join("internal", "v3turbo", "testdata", "tokenizer.json"))
	if err != nil {
		panic(err)
	}
	const h, heads, kv, headDim, ff = 32, 2, 1, 16, 48
	model := map[string]any{
		"model_type": "vieneu_v3", "audio_sample_rate": 48000, "n_vq": 16, "text_vocab_size": 419, "audio_vocab_size": sizes.audioVocab,
		"hidden_size": h, "num_hidden_layers": 1, "num_attention_heads": heads, "num_key_value_heads": kv, "head_dim": headDim,
		"intermediate_size": ff, "max_position_embeddings": sizes.positions, "rope_theta": 10000, "rms_norm_eps": 1e-6,
		"local_num_hidden_layers": 1, "local_num_attention_heads": heads, "local_intermediate_size": ff,
		"use_speaker_embedding": true, "speaker_embedding_dim": sizes.embedding,
		"text_prompt_start_token_id": 3, "text_prompt_end_token_id": 4, "speech_generation_start_token_id": 5,
		"speech_generation_end_token_id": 6, "audio_ref_slot_token_id": 7, "default_style_token_id": 16, "style_0_token_id": 16,
	}
	const dim, rvq, codeDim = 16, 12, 8
	patch := sizes.frame / 2 // two channels, by the 4 of the other patches
	transformer := func(in, out int) map[string]any {
		return map[string]any{
			"module_type": "Transformer", "input_dimension": in, "output_dimension": out, "d_model": 16, "num_heads": 2, "num_layers": 1,
			"dim_feedforward": 16, "causal": true, "context_duration": 1, "norm": "layer_norm", "positional_embedding": "rope",
			"max_period": 10000, "gating": "none", "layer_scale": 0.01,
		}
	}
	patches := func(n int) map[string]any {
		return map[string]any{"module_type": "PatchedPretransform", "patch_size": n}
	}
	codec := map[string]any{
		"sampling_rate": 48000, "downsample_rate": sizes.frame, "number_channels": 2, "enable_channel_interleave": true,
		"encoder_kwargs": []any{patches(patch), transformer(patch, dim/4), patches(4)},
		"decoder_kwargs": []any{patches(4), transformer(dim/4, patch), patches(patch)},
		"quantizer_kwargs": map[string]any{
			"input_dim": dim, "rvq_dim": rvq, "output_dim": dim, "num_quantizers": 16, "codebook_size": sizes.codebook,
			"codebook_dim": codeDim, "quantizer_type": "rlfq",
		},
	}

	var infos, data []byte
	tensors := 0
	add := func(name string, shape ...int) {
		n := 1
		infos = append(infos, ggufString(name)...)
		infos = le.AppendUint32(infos, uint32(len(shape)))
		for _, d := range slices.Backward(shape) {
			infos = le.AppendUint64(infos, uint64(d))
			n *= d
		}
		infos = le.AppendUint64(le.AppendUint32(infos, 0), uint64(len(data))) // type F32
		r := rand.New(rand.NewPCG(uint64(crc32.ChecksumIEEE([]byte(name))), 0))
		base := float32(0)
		if strings.Contains(name, "norm") && strings.HasSuffix(name, "weight") || strings.HasSuffix(name, "original0") || strings.HasSuffix(name, "scale") {
			base = 1
		}
		for range n {
			data = le.AppendUint32(data, math.Float32bits(base+0.25*float32(r.NormFloat64())))
		}
		for len(data)%32 != 0 {
			data = append(data, 0)
		}
		tensors++
	}
	addModel := func(name string, shape ...int) { add("model_weights/"+name, shape...) }
	addModel("text_embeddings.weight", 419, h)
	for i := range 16 {
		addModel(fmt.Sprintf("audio_embeddings.%d.weight", i), sizes.audioVocab, h)
	}
	addModel("xvec_proj.0.weight", h, sizes.embedding)
	addModel("xvec_proj.0.bias", h)
	addModel("xvec_proj.1.weight", h)
	addModel("xvec_proj.1.bias", h)
	for name, shape := range map[string][]int{
		"input_layernorm": {h}, "post_attention_layernorm": {h}, "self_attn.q_norm": {headDim}, "self_attn.k_norm": {headDim},
		"self_attn.q_proj": {heads * headDim, h}, "self_attn.k_proj": {kv * headDim, h}, "self_attn.v_proj": {kv * headDim, h},
		"self_attn.o_proj": {h, heads * headDim}, "mlp.gate_proj": {ff, h}, "mlp.up_proj": {ff, h}, "mlp.down_proj": {h, ff},
	} {
		addModel("semantic_backbone.layers.0."+name+".weight", shape...)
	}
	for name, shape := range map[string][]int{
		"norm1": {h}, "norm2": {h}, "attn.q_norm": {h / heads}, "attn.k_norm": {h / heads}, "attn.qkv": {3 * h, h},
		"attn.o_proj": {h, h}, "ff_gate": {ff, h}, "ff_up": {ff, h}, "ff_down": {h, ff},
	} {
		addModel("acoustic_decoder.layers.0."+name+".weight", shape...)
	}
	addModel("semantic_backbone.norm.weight", h)
	addModel("acoustic_decoder.norm.weight", h)
	addModel("acoustic_decoder.slot_pos_emb.weight", 17, h)

	const codecPrefix = "speech_tokenizer_weights/"
	for name, dims := range map[string][2]int{"encoder": {patch, dim / 4}, "decoder": {dim / 4, patch}} {
		p := codecPrefix + name + ".1."
		add(p+"input_proj.weight", 16, dims[0])
		add(p+"output_proj.weight", dims[1], 16)
		p += "transformer.layers.0."
		add(p+"self_attn.in_proj.weight", 48, 16)
		add(p+"self_attn.out_proj.weight", 16, 16)
		add(p+"ffn.0.weight", 16, 16)
		add(p+"ffn.2.weight", 16, 16)
		for _, v := range []string{"layer_scale_1.scale", "layer_scale_2.scale", "norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"} {
			add(p+v, 16)
		}
	}
	conv := func(name string, out, in int) {
		add(codecPrefix+name+".bias", out)
		add(codecPrefix+name+".parametrizations.weight.original0", out, 1, 1)
		add(codecPrefix+name+".parametrizations.weight.original1", out, in, 1)
	}
	conv("quantizer.input_proj", rvq, dim)
	conv("quantizer.output_proj", dim, rvq)
	for i := range 16 {
		q := fmt.Sprintf("quantizer.quantizers.%d.", i)
		add(codecPrefix+q+"codebook.weight", sizes.codebook, codeDim)
		conv(q+"in_proj", codeDim, rvq)
		conv(q+"out_proj", rvq, codeDim)
	}

	var names, offsets, files []byte
	offsets = le.AppendUint64(offsets, 0)
	embed := func(name string, content []byte) {
		names = append(names, ggufString(name)...)
		files = append(files, content...)
		offsets = le.AppendUint64(offsets, uint64(len(files)))
	}
	for name, v := range map[string]any{"config.json": model, "speech_tokenizer/config.json": codec} {
		raw, err := json.Marshal(v)
		if err != nil {
			panic(err)
		}
		embed(name, raw)
	}
	embed("tokenizer.json", tokenizer)

	const str, u64, u8, array = 8, 10, 0, 9
	out := le.AppendUint64(le.AppendUint64(le.AppendUint32([]byte("GGUF"), 3), uint64(tensors)), 3)
	for _, kv := range []struct {
		key  string
		body []byte
	}{
		{"audiocpp.embedded_files.names", ggufArray(str, 3, names)},
		{"audiocpp.embedded_files.offsets", ggufArray(u64, 4, offsets)},
		{"audiocpp.embedded_files.data", ggufArray(u8, len(files), files)},
	} {
		out = append(le.AppendUint32(append(out, ggufString(kv.key)...), array), kv.body...)
	}
	out = append(out, infos...)
	for len(out)%32 != 0 {
		out = append(out, 0)
	}
	return append(out, data...)
}

// tinyModel is written once for all tests.
var tinyModel = sync.OnceValue(func() []byte { return tinyGGUF(realSizes) })

// tinyVoice returns the made-up voice with a name.
func tinyVoice(name string) *Voice {
	r := rand.New(rand.NewPCG(uint64(crc32.ChecksumIEEE([]byte(name))), 1))
	v := &Voice{Name: name}
	for range 10 {
		var frame [16]int32
		for i := range frame {
			frame[i] = r.Int32N(codebookSize)
		}
		v.RefCodes = append(v.RefCodes, frame)
	}
	for range embeddingSize {
		v.SpeakerEmb = append(v.SpeakerEmb, float32(r.NormFloat64()))
	}
	return v
}

// tinyOptions makes a directory with all that the engine needs.
func tinyOptions(t testing.TB, model []byte) Options {
	t.Helper()
	home := t.TempDir()
	opts := Options{
		Home: home, ModelPath: filepath.Join(home, "model.gguf"), DictPath: miniDict, VoicesDir: filepath.Join(home, "voices"),
		Threads: 2, AllowScalar: true, Logger: slog.New(slog.DiscardHandler),
	}
	if err := os.WriteFile(opts.ModelPath, model, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(opts.VoicesDir, 0o700); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"doan_trang", "xuan_vinh"} {
		if err := writeVoice(filepath.Join(opts.VoicesDir, name), tinyVoice(name)); err != nil {
			t.Fatal(err)
		}
	}
	return opts
}

func open(t testing.TB, opts Options) *Engine {
	t.Helper()
	e, err := Open(t.Context(), opts)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := e.Close(); err != nil {
			t.Error(err)
		}
	})
	return e
}

func openTiny(t testing.TB) *Engine {
	t.Helper()
	return open(t, tinyOptions(t, tinyModel()))
}

// raceEnabled reports whether the race detector is on. It makes the models some 100
// times slower, and then the tests use less of them.
var raceEnabled = sync.OnceValue(func() bool {
	info, _ := debug.ReadBuildInfo()
	return info != nil && slices.Contains(info.Settings, debug.BuildSetting{Key: "-race", Value: "true"})
})
