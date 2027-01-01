package moss

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"hash/crc32"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"runtime/debug"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/duongbui234/vieneu-tts-go/internal/assets"
	"github.com/duongbui234/vieneu-tts-go/internal/gguf"
	"github.com/duongbui234/vieneu-tts-go/internal/kernels"
)

// The tiny codec has made-up weights, which testdata/golden.py computes with the
// same formulas. Its context windows are 7 and 5 tokens, and it has 2 and 4
// tokens per frame there.

const tinyFrames, tinySamples = 45, 45*12 - 5

// mix returns the first n numbers of the pseudo-random sequence called name.
func mix(name string, n int) []uint32 {
	out := make([]uint32, n)
	seed := crc32.ChecksumIEEE([]byte(name))
	for i := range out {
		x := seed + uint32(i)*2654435761
		x ^= x >> 16
		x *= 2246822507
		x ^= x >> 13
		x *= 3266489909
		out[i] = x ^ x>>16
	}
	return out
}

// fractions returns n multiples of 1/1024 in [-1, 1).
func fractions(name string, n int) []float32 {
	out := make([]float32, n)
	for i, x := range mix(name, n) {
		out[i] = (float32(x%2048) - 1024) / 1024
	}
	return out
}

// tinyTensor makes the named tensor, in F16 if it is a plain matrix.
func tinyTensor(name string, shape ...int) *gguf.Tensor {
	t := &gguf.Tensor{Shape: shape, GGMLType: gguf.TypeF32}
	base, slope := float32(0), float32(0.5)
	switch {
	case strings.HasSuffix(name, "original0"):
		base, slope = 1, 0.25
	case strings.Contains(name, ".norm") && strings.HasSuffix(name, "weight"):
		base, slope = 1, 0.5
	case strings.HasSuffix(name, "scale"):
		base, slope = 0.5, 0.25
	case strings.HasSuffix(name, "codebook.weight"):
		base, slope = 0, 1
	}
	if len(shape) == 2 {
		t.GGMLType = gguf.TypeF16
	}
	for _, v := range fractions(name, t.NumElems()) {
		v = base + float32(slope*v)
		if t.GGMLType == gguf.TypeF16 {
			t.Data = binary.LittleEndian.AppendUint16(t.Data, f16(v))
		} else {
			t.Data = binary.LittleEndian.AppendUint32(t.Data, math.Float32bits(v))
		}
	}
	return t
}

// f16 encodes a value that is exact in F16 and not subnormal there.
func f16(v float32) uint16 {
	if v == 0 {
		return 0
	}
	b := math.Float32bits(v)
	h := uint16(b>>16)&0x8000 | uint16(b>>23&0xff-112)<<10 | uint16(b>>13)&0x3ff
	if gguf.F16ToF32(h) != v {
		panic(fmt.Sprintf("%v is not exact in F16", v))
	}
	return h
}

func readTestdata(t testing.TB, name string) []byte {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", name))
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func f32s(b []byte) []float32 {
	out := make([]float32, len(b)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return out
}

// tinyFile makes a GGUF file with the tiny codec.
func tinyFile(t testing.TB) *gguf.File {
	return madeUpFile(t, readTestdata(t, "tiny_config.json"))
}

func madeUpFile(t testing.TB, raw []byte) *gguf.File {
	t.Helper()
	var cfg struct {
		Encoder   []map[string]any `json:"encoder_kwargs"`
		Decoder   []map[string]any `json:"decoder_kwargs"`
		Quantizer map[string]any   `json:"quantizer_kwargs"`
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatal(err)
	}
	f := &gguf.File{EmbeddedFiles: map[string][]byte{"speech_tokenizer/config.json": raw}, Tensors: map[string]*gguf.Tensor{}}
	add := func(name string, shape ...int) {
		tensor := tinyTensor(name, shape...)
		tensor.Name = "speech_tokenizer_weights/" + name
		f.Tensors[tensor.Name] = tensor
	}
	for side, modules := range map[string][]map[string]any{"encoder": cfg.Encoder, "decoder": cfg.Decoder} {
		for i, m := range modules {
			if m["module_type"] != "Transformer" {
				continue
			}
			num := func(key string) int { return int(m[key].(float64)) }
			p, d, ff := fmt.Sprintf("%s.%d.", side, i), num("d_model"), num("dim_feedforward")
			add(p+"input_proj.weight", d, num("input_dimension"))
			add(p+"output_proj.weight", num("output_dimension"), d)
			for l := range num("num_layers") {
				p := fmt.Sprintf("%stransformer.layers.%d.", p, l)
				add(p+"self_attn.in_proj.weight", 3*d, d)
				add(p+"self_attn.out_proj.weight", d, d)
				add(p+"ffn.0.weight", ff, d)
				add(p+"ffn.2.weight", d, ff)
				for _, v := range []string{"layer_scale_1.scale", "layer_scale_2.scale", "norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"} {
					add(p+v, d)
				}
			}
		}
	}
	conv := func(name string, out, in int) {
		add(name+".bias", out)
		add(name+".parametrizations.weight.original0", out, 1, 1)
		add(name+".parametrizations.weight.original1", out, in, 1)
	}
	num := func(key string) int { return int(cfg.Quantizer[key].(float64)) }
	rvq, dim := num("rvq_dim"), num("codebook_dim")
	conv("quantizer.input_proj", rvq, num("input_dim"))
	conv("quantizer.output_proj", num("output_dim"), rvq)
	for i := range 16 {
		p := fmt.Sprintf("quantizer.quantizers.%d.", i)
		add(p+"codebook.weight", num("codebook_size"), dim)
		conv(p+"in_proj", dim, rvq)
		conv(p+"out_proj", rvq, dim)
	}
	return f
}

func newPool(t testing.TB, threads int) *kernels.Pool {
	p := kernels.NewPool(threads)
	t.Cleanup(p.Close)
	return p
}

func tinyCodec(t testing.TB, pool *kernels.Pool) *Codec {
	t.Helper()
	c, err := Load(tinyFile(t), pool)
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func randomCodes(frames, size int) [][16]int32 {
	out := make([][16]int32, frames)
	for i, x := range mix("codes", 16*frames) {
		out[i/16][i%16] = int32(x % uint32(size))
	}
	return out
}

func wantClose(t *testing.T, what string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Errorf("%s: %d values, want %d", what, len(got), len(want))
		return
	}
	worst, at := 0.0, 0
	for i := range got {
		if d := math.Abs(float64(got[i]) - float64(want[i])); !(d <= worst) {
			worst, at = d, i
		}
	}
	if !(worst <= tol) {
		t.Errorf("%s: value %d is %v, want %v (largest difference %.2g)", what, at, got[at], want[at], worst)
	}
}

// inChunks decodes codes with chunks of the given sizes, used in turn.
func inChunks(t testing.TB, sd *StreamDecoder, codes [][16]int32, sizes ...int) []float32 {
	t.Helper()
	var out []float32
	for i := 0; len(codes) > 0; i++ {
		n := min(sizes[i%len(sizes)], len(codes))
		chunk, err := sd.DecodeChunk(codes[:n])
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, chunk...)
		codes = codes[n:]
	}
	return out
}

func TestWeightNormRLFQAndPatchTransform(t *testing.T) {
	w, err := weightNorm([]float32{2, -1}, []float32{3, 4, 0, 0, 0, 0.5}, 3)
	if err != nil {
		t.Fatal(err)
	}
	wantClose(t, "weight norm", w, []float32{1.2, 1.6, 0, 0, 0, -1}, 1e-7)
	if _, err := weightNorm([]float32{1, 1}, []float32{1, 2, 0, 0}, 2); err == nil {
		t.Error("a zero row has no direction, but weightNorm gave no error")
	}

	// Two channels, patches of two: the channels stay apart.
	out := make([]float32, 8)
	patch(out, []float32{1, 10, 2, 20, 3, 30, 4, 40}, 2, 2)
	wantClose(t, "patch", out, []float32{1, 2, 10, 20, 3, 4, 30, 40}, 0)
	for _, c := range []struct{ dim, size, patches int }{{192, 4, 5}, {384, 2, 3}, {1, 240, 4}} {
		x := fractions("x", c.dim*c.size*c.patches)
		y, z := make([]float32, len(x)), make([]float32, len(x))
		patch(y, x, c.dim, c.size)
		unpatch(z, y, c.dim, c.size)
		if !slices.Equal(x, z) {
			t.Errorf("unpatch does not undo patch for %+v", c)
		}
	}
}

// The golden files pin the whole computation to an independent implementation
// with full attention masks.

func TestGoldenDecode(t *testing.T) {
	want := f32s(readTestdata(t, "decode.f32"))
	codes := randomCodes(tinyFrames, 16)
	var first []float32
	for _, threads := range []int{0, 1, 3} {
		var pool *kernels.Pool // nil for 0
		if threads > 0 {
			pool = newPool(t, threads)
		}
		c := tinyCodec(t, pool)
		if c.SampleRate() != 48000 || c.DownsampleRate() != 12 {
			t.Errorf("rates %d and %d", c.SampleRate(), c.DownsampleRate())
		}
		got, err := c.DecodeFull(codes)
		if err != nil {
			t.Fatal(err)
		}
		wantClose(t, fmt.Sprintf("DecodeFull with %d threads", threads), got, want, 2e-5)
		if first == nil {
			first = got
		} else if !slices.Equal(got, first) {
			t.Errorf("the samples with %d threads differ from those with one", threads)
		}
		for _, sizes := range [][]int{{1}, {2}, {3}, {8}, {44}, {5, 1, 33}, {tinyFrames}} {
			wantClose(t, fmt.Sprintf("chunks of %v with %d threads", sizes, threads), inChunks(t, c.NewStreamDecoder(), codes, sizes...), want, 2e-5)
		}
	}
}

func TestGoldenEncode(t *testing.T) {
	audio := fractions("audio", tinySamples)
	for i := range audio {
		audio[i] /= 2
	}
	want := readTestdata(t, "encode.u8")
	for _, pool := range []*kernels.Pool{nil, newPool(t, 3)} {
		c := tinyCodec(t, pool)
		got, err := c.Encode(audio)
		if err != nil || len(got) != tinyFrames {
			t.Fatalf("%d frames, error %v", len(got), err)
		}
		for i, v := range want {
			if got[i/16][i%16] != int32(v) {
				t.Errorf("frame %d, codebook %d: code %d, want %d", i/16, i%16, got[i/16][i%16], v)
			}
		}
	}
}

func TestStreamDecoderReset(t *testing.T) {
	c := tinyCodec(t, newPool(t, 2))
	codes := randomCodes(tinyFrames, 16)
	sd := c.NewStreamDecoder()
	want := inChunks(t, sd, codes, 4)
	keep := slices.Clone(want)
	first, err := sd.DecodeChunk(codes[:3]) // goes on after the codes above
	if err != nil {
		t.Fatal(err)
	}
	if slices.Equal(first, want[:3*12]) {
		t.Error("the decoder ignores what came before")
	}
	firstCopy := slices.Clone(first)
	sd.Reset()
	if got := inChunks(t, sd, codes, 4); !slices.Equal(got, keep) {
		t.Error("output after Reset differs from that of a new decoder")
	}
	if !slices.Equal(first, firstCopy) || !slices.Equal(want, keep) {
		t.Error("a later call changed a returned slice")
	}

	// A refused chunk leaves no trace, with or without Reset.
	sd.Reset()
	got := inChunks(t, sd, codes[:20], 7)
	bad := slices.Clone(codes[20:25])
	bad[4][15] = 16
	if out, err := sd.DecodeChunk(bad); err == nil || out != nil {
		t.Errorf("code 16 of 16 gave %d samples, error %v", len(out), err)
	}
	if out, err := sd.DecodeChunk(nil); err != nil || len(out) != 0 {
		t.Errorf("no codes gave %d samples, error %v", len(out), err)
	}
	wantClose(t, "around a refused chunk", append(got, inChunks(t, sd, codes[20:], 7)...), keep, 1e-5)
}

func TestStreamDecoderAllocations(t *testing.T) {
	c := tinyCodec(t, newPool(t, 2))
	sd := c.NewStreamDecoder()
	codes := randomCodes(8, 16)
	inChunks(t, sd, codes, 8)
	// Long enough to compact the caches several times.
	if n := testing.AllocsPerRun(20, func() { sd.DecodeChunk(codes) }); n > 1 {
		t.Errorf("DecodeChunk makes %v allocations, want only its result", n)
	}
}

func TestDecodeErrorsAndEdges(t *testing.T) {
	c := tinyCodec(t, nil)
	for _, bad := range []int32{-1, 16, math.MinInt32, math.MaxInt32} {
		codes := randomCodes(3, 16)
		codes[2][7] = bad
		if out, err := c.DecodeFull(codes); err == nil || out != nil {
			t.Errorf("code %d: %d samples, error %v", bad, len(out), err)
		}
	}
	if out, err := c.DecodeFull(nil); err != nil || len(out) != 0 {
		t.Errorf("no codes: %d samples, error %v", len(out), err)
	}
}

func TestEncodeEdges(t *testing.T) {
	c := tinyCodec(t, nil)
	audio := fractions("audio", 24)
	for _, n := range []int{0, 1, 12, 13} {
		if codes, err := c.Encode(audio[:n]); err != nil || len(codes) != (n+11)/12 {
			t.Errorf("%d samples: %d frames, error %v", n, len(codes), err)
		}
	}
	for _, bad := range []float64{math.NaN(), math.Inf(1)} {
		if codes, err := c.Encode([]float32{0, float32(bad)}); err == nil || codes != nil {
			t.Errorf("%v: %d frames, error %v", bad, len(codes), err)
		}
	}
	if codes, err := c.Encode(make([]float32, 100)); err != nil || len(codes) != 9 {
		t.Errorf("silence: %d frames, error %v", len(codes), err)
	}
}

// TestEncodeLimit has frames of 384 samples, to get to 8 s with fewer of them.
func TestEncodeLimit(t *testing.T) {
	raw := strings.NewReplacer(`"downsample_rate": 12`, `"downsample_rate": 384`, `"patch_size": 6`, `"patch_size": 192`,
		`"input_dimension": 6, "output_dimension": 4`, `"input_dimension": 192, "output_dimension": 4`,
		`"input_dimension": 4, "output_dimension": 6`, `"input_dimension": 4, "output_dimension": 192`,
		"0.0003125", "0.01", "0.000875", "0.028").Replace(string(readTestdata(t, "tiny_config.json")))
	c, err := Load(madeUpFile(t, []byte(raw)), nil)
	if err != nil {
		t.Fatal(err)
	}
	audio := fractions("audio", 384_000+385)
	long, err := c.Encode(audio)
	if err != nil || len(long) != 1000 {
		t.Fatalf("%d samples: %d frames, error %v", len(audio), len(long), err)
	}
	if cut, err := c.Encode(audio[:384_000]); err != nil || !slices.Equal(cut, long) {
		t.Errorf("what follows 8 s changes the codes, error %v", err)
	}
}

func TestConcurrentUse(t *testing.T) {
	c := tinyCodec(t, newPool(t, 3))
	codes := randomCodes(tinyFrames, 16)
	audio, err := c.DecodeFull(codes)
	if err != nil {
		t.Fatal(err)
	}
	back, err := c.Encode(audio)
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for range 3 {
		wg.Go(func() {
			if got, err := c.DecodeFull(codes); err != nil || !slices.Equal(got, audio) {
				t.Errorf("concurrent DecodeFull differs, error %v", err)
			}
		})
		wg.Go(func() {
			if got, err := c.Encode(audio); err != nil || !slices.Equal(got, back) {
				t.Errorf("concurrent Encode differs, error %v", err)
			}
		})
		wg.Go(func() {
			sd := c.NewStreamDecoder()
			var got []float32
			for rest := codes; len(rest) > 0; rest = rest[3:] {
				chunk, err := sd.DecodeChunk(rest[:3])
				if err != nil {
					t.Error(err)
				}
				got = append(got, chunk...)
			}
			wantClose(t, "concurrent stream", got, audio, 2e-5)
		})
	}
	wg.Wait()
}

// transformerJSON returns a transformer of a config.
func transformerJSON(in, out, dModel, heads, layers, ff int, seconds float64) string {
	return fmt.Sprintf(`{"module_type": "Transformer", "input_dimension": %d, "output_dimension": %d, "d_model": %d,
		"num_heads": %d, "num_layers": %d, "dim_feedforward": %d, "causal": true, "context_duration": %v, "norm": "layer_norm",
		"positional_embedding": "rope", "max_period": 10000, "gating": "none", "layer_scale": 0.01}`, in, out, dModel, heads, layers, ff, seconds)
}

func patchJSON(size int) string {
	return fmt.Sprintf(`{"module_type": "PatchedPretransform", "patch_size": %d}`, size)
}

// configJSON returns a config with the real codebooks. inOutDim is the dimension
// of the quantizer's input and output.
func configJSON(downsampleRate, inOutDim int, encoder, decoder []string) []byte {
	return fmt.Appendf(nil, `{"sampling_rate": 48000, "downsample_rate": %d, "number_channels": 2, "enable_channel_interleave": true,
		"encoder_kwargs": [%s], "decoder_kwargs": [%s], "quantizer_kwargs": {"input_dim": %d, "rvq_dim": 512, "output_dim": %d,
		"num_quantizers": 16, "codebook_size": 1024, "codebook_dim": 8, "quantizer_type": "rlfq"}}`,
		downsampleRate, strings.Join(encoder, ","), strings.Join(decoder, ","), inOutDim, inOutDim)
}

// realConfig returns a config with the dimensions of the real one and the given
// context windows, in seconds, of the decoder's transformers.
func realConfig(s1, s2, s3, s4 float64) []byte {
	encoder := []string{
		patchJSON(240), transformerJSON(240, 384, 256, 4, 4, 1024, 4),
		patchJSON(2), transformerJSON(768, 384, 256, 4, 2, 1024, 6),
		patchJSON(2), transformerJSON(768, 384, 256, 4, 2, 1024, 8),
		patchJSON(2), transformerJSON(768, 192, 256, 4, 4, 1024, 10), patchJSON(4),
	}
	decoder := []string{
		patchJSON(4), transformerJSON(192, 768, 256, 4, 4, 1024, s1),
		patchJSON(2), transformerJSON(384, 768, 256, 4, 2, 1024, s2),
		patchJSON(2), transformerJSON(384, 768, 256, 4, 2, 1024, s3),
		patchJSON(2), transformerJSON(384, 240, 256, 4, 4, 1024, s4), patchJSON(240),
	}
	return configJSON(3840, 768, encoder, decoder)
}

// floats counts the float32 values in the slices that v leads to, except in
// what states share.
func floats(v reflect.Value) int {
	n := 0
	switch v.Kind() {
	case reflect.Pointer:
		switch v.Type() {
		case reflect.TypeFor[*Codec](), reflect.TypeFor[*stack](), reflect.TypeFor[*transformer](), reflect.TypeFor[*kernels.Pool]():
			return 0
		}
		if !v.IsNil() {
			n = floats(v.Elem())
		}
	case reflect.Struct:
		for i := range v.NumField() {
			n += floats(v.Field(i))
		}
	case reflect.Slice:
		if v.Type().Elem().Kind() == reflect.Float32 {
			return v.Cap()
		}
		for i := range v.Len() {
			n += floats(v.Index(i))
		}
	}
	return n
}

// TestStateBytes checks that what Load allows is what the states allocate.
func TestStateBytes(t *testing.T) {
	const threads = 3
	pool := newPool(t, threads)
	c, f := tinyCodec(t, pool), tinyFile(t)
	cfg, err := parseConfig(f, threads)
	if err != nil {
		t.Fatal(err)
	}
	scratch := c.quant.decodeScratch(maxFrames)
	if got, want := floats(reflect.ValueOf(c.NewStreamDecoder())), stateBytes(cfg.DecoderKwargs, scratch, threads); int64(4*got) != want || got == 0 {
		t.Errorf("a StreamDecoder has %d bytes, stateBytes is %d", 4*got, want)
	}
	if got, want := floats(reflect.ValueOf(c.encoder.newState(pool, unlimited))), stateBytes(cfg.EncoderKwargs, 0, threads); int64(4*got) != want || got == 0 {
		t.Errorf("an encoder state has %d bytes, stateBytes is %d", 4*got, want)
	}

	// The real codec is far from the limit, even with many threads.
	f.EmbeddedFiles[configFile] = realConfig(10, 8, 6, 4)
	if cfg, err = parseConfig(f, 64); err != nil {
		t.Fatal(err)
	}
	for _, modules := range [][]moduleConfig{cfg.EncoderKwargs, cfg.DecoderKwargs} {
		if n := stateBytes(modules, 0, 4); n < 40<<20 || n > 50<<20 {
			t.Errorf("the real state has %d bytes, want about 43 MiB", n)
		}
	}
}

// TestInexactLayerScale has products that F32 cannot hold exactly, as those of
// real scales are. The check for overflow must not take the rounding for one.
func TestInexactLayerScale(t *testing.T) {
	const prefix = tensorPrefix + "decoder.3.transformer.layers.0."
	f := tinyFile(t)
	scales := []float32{0.3, 0.1}
	for _, name := range []string{"layer_scale_1.scale", "layer_scale_2.scale"} {
		data := f.Tensors[prefix+name].Data
		for i := range len(data) / 4 {
			binary.LittleEndian.PutUint32(data[4*i:], math.Float32bits(scales[i%2]))
		}
	}
	c, err := Load(f, nil)
	if err != nil {
		t.Fatal(err)
	}
	l := c.decoder.modules[3].transformer.layers[0]
	for name, m := range map[string]*gguf.F32Matrix{"self_attn.out_proj.weight": l.attnOut, "ffn.2.weight": l.ff2} {
		want, err := f.Tensors[prefix+name].ToF32Slice()
		if err != nil {
			t.Fatal(err)
		}
		for i := range want {
			want[i] = float32(want[i] * scales[i/m.Cols%2])
		}
		wantClose(t, name, m.Data, want, 0)
	}
}

// TestStateErrorRoundsUp is about the message just above the limit.
func TestStateErrorRoundsUp(t *testing.T) {
	patch := []moduleConfig{{ModuleType: patchModule}}
	if err := checkState(patch, maxState/4, 1); err != nil {
		t.Errorf("at the limit: %v", err)
	}
	if err := checkState(patch, maxState/4+1, 1); err == nil || !strings.Contains(err.Error(), "need 257 MiB") {
		t.Errorf("just above the limit: error %v, want one about 257 MiB", err)
	}
}

func TestLoadErrors(t *testing.T) {
	edit := func(old, new string) func(*gguf.File) {
		return func(f *gguf.File) {
			raw := string(f.EmbeddedFiles["speech_tokenizer/config.json"])
			if !strings.Contains(raw, old) {
				panic("config has no " + old)
			}
			f.EmbeddedFiles["speech_tokenizer/config.json"] = []byte(strings.Replace(raw, old, new, 1))
		}
	}
	config := func(raw []byte) func(*gguf.File) {
		return func(f *gguf.File) { f.EmbeddedFiles["speech_tokenizer/config.json"] = raw }
	}
	// set writes a little-endian number into the third value of a tensor.
	set := func(tensor string, value uint32) func(*gguf.File) {
		return func(f *gguf.File) {
			data := f.Tensors[tensor].Data
			if f.Tensors[tensor].GGMLType == gguf.TypeF16 {
				binary.LittleEndian.PutUint16(data[4:], uint16(value))
			} else {
				binary.LittleEndian.PutUint32(data[8:], value)
			}
		}
	}
	const (
		weights  = "speech_tokenizer_weights/"
		codebook = weights + "quantizer.quantizers.15.codebook.weight"
		bias     = weights + "quantizer.output_proj.bias"
		gain     = weights + "quantizer.output_proj.parametrizations.weight.original0"
		ffn      = weights + "decoder.3.transformer.layers.0.ffn."
		scale    = weights + "decoder.3.transformer.layers.0.layer_scale_2.scale"
	)
	nan, inf, huge := math.Float32bits(float32(math.NaN())), math.Float32bits(float32(math.Inf(1))), math.Float32bits(1e38)
	const inProj = "speech_tokenizer_weights/quantizer.quantizers.3.in_proj.parametrizations.weight.original1"
	for name, c := range map[string]struct {
		change func(*gguf.File)
		want   string // part of the error
	}{
		"no config":       {func(f *gguf.File) { clear(f.EmbeddedFiles) }, "speech_tokenizer/config.json"},
		"broken config":   {edit("{", "["), "speech_tokenizer/config.json"},
		"empty config":    {func(f *gguf.File) { f.EmbeddedFiles["speech_tokenizer/config.json"] = []byte("{}") }, "sampling_rate"},
		"missing tensor":  {func(f *gguf.File) { delete(f.Tensors, inProj) }, inProj},
		"wrong shape":     {func(f *gguf.File) { f.Tensors[inProj].Shape = []int{10, 4, 1} }, inProj},
		"wrong rank":      {func(f *gguf.File) { f.Tensors[inProj].Shape = []int{40} }, inProj},
		"short data":      {func(f *gguf.File) { f.Tensors[inProj].Data = f.Tensors[inProj].Data[4:] }, inProj},
		"no direction":    {func(f *gguf.File) { clear(f.Tensors[inProj].Data) }, "in_proj"},
		"mono":            {edit(`"number_channels": 2`, `"number_channels": 1`), "number_channels"},
		"no interleave":   {edit(`"enable_channel_interleave": true`, `"enable_channel_interleave": false`), "enable_channel_interleave"},
		"norm":            {edit("layer_norm", "rms_norm"), "norm"},
		"gating":          {edit(`"gating": "none"`, `"gating": "silu"`), "gating"},
		"positions":       {edit(`"rope"`, `"sin"`), "positional_embedding"},
		"not causal":      {edit(`"causal": true`, `"causal": false`), "causal"},
		"no layer scale":  {edit(`"layer_scale": 0.01`, `"layer_scale": null`), "layer_scale"},
		"rvq":             {edit(`"rlfq"`, `"rvq"`), "quantizer_type"},
		"module":          {edit(`"Transformer"`, `"Mamba"`), "Mamba"},
		"32 codebooks":    {edit(`"num_quantizers": 16`, `"num_quantizers": 32`), "num_quantizers"},
		"heads":           {edit(`"num_heads": 2`, `"num_heads": 3`), "num_heads"},
		"no heads":        {edit(`"num_heads": 2`, `"num_heads": 0`), "num_heads"},
		"odd head":        {edit(`"num_heads": 2`, `"num_heads": 8`), "num_heads"},
		"patch":           {edit(`"patch_size": 6`, `"patch_size": 5`), "patch"},
		"negative patch":  {edit(`"patch_size": 6`, `"patch_size": -6`), "patch_size"},
		"dimension":       {edit(`"output_dimension": 4`, `"output_dimension": 5`), "dimension"},
		"rate":            {edit(`"downsample_rate": 12`, `"downsample_rate": 24`), "encoder"},
		"no layers":       {edit(`"num_layers": 1`, `"num_layers": 0`), "num_layers"},
		"many layers":     {edit(`"num_layers": 1`, `"num_layers": 60000`), "MiB"},
		"huge context":    {edit(`"context_duration": 0.0003125`, `"context_duration": 1e300`), "context_duration"},
		"no context":      {edit(`"context_duration": 0.0003125`, `"context_duration": 0`), "context_duration"},
		"period":          {edit(`"max_period": 10000`, `"max_period": -1`), "max_period"},
		"identity":        {edit(`"rvq_dim": 10`, `"rvq_dim": 12`), "rvq_dim"},
		"huge dimension":  {edit(`"codebook_size": 16`, `"codebook_size": 9000000000000000000`), "codebook_size"},
		"wrong codebooks": {edit(`"codebook_size": 16`, `"codebook_size": 32`), "codebook.weight"},

		"missing layer": {edit(`"num_layers": 1`, `"num_layers": 2`), "layers.1."},
		"sampling rate": {edit(`"sampling_rate": 48000`, `"sampling_rate": 24000`), "sampling_rate"},
		"low rate":      {edit(`"sampling_rate": 48000`, `"sampling_rate": 47999`), "sampling_rate"},
		"NaN in F16":    {set(ffn+"0.weight", 0x7e00), ffn + "0.weight"},
		"Inf in F16":    {set(codebook, 0xfc00), codebook},
		"NaN in F32":    {set(bias, nan), bias},
		"Inf in F32":    {set(gain, inf), gain},
		"NaN scale":     {set(scale, nan), scale},
		"huge scale": {func(f *gguf.File) {
			set(scale, huge)(f)
			copy(f.Tensors[ffn+"2.weight"].Data, bytes.Repeat([]byte{0x44}, 2*12*12)) // 4.27 in F16
		}, ffn + "2.weight"},
		// These would take 1.6 GB and 1 TB.
		"long contexts": {config(realConfig(65536./50, 65536./100, 65536./200, 65536./400)), "MiB"},
		"wide and long": {func(f *gguf.File) {
			*f = *madeUpFile(t, configJSON(32768, 12,
				[]string{patchJSON(65536), transformerJSON(65536, 12, 2, 1, 1, 2, 10)},
				[]string{transformerJSON(12, 65536, 2, 1, 1, 2, 10), patchJSON(65536),
					transformerJSON(1, 65536, 2, 1, 1, 2, 0.01), transformerJSON(65536, 1, 2, 1, 1, 2, 0.01)}))
		}, "MiB"},
	} {
		f := tinyFile(t)
		c.change(f)
		codec, err := Load(f, nil)
		if err == nil || codec != nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: codec %v, error %v, want one about %q", name, codec != nil, err, c.want)
		}
	}
}

// Real model.

const needModel = "no real model: set VIENEU_TEST_GGUF, or put it at .scratch/vieneu-app/engine/q8.gguf or in the cache with `vieneu download`"

// firstExisting returns the first path that exists, skipping empty ones, or "".
func firstExisting(paths ...string) string {
	for _, p := range paths {
		if p == "" {
			continue
		}
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	return ""
}

// raceEnabled reports whether the race detector is on. It makes the real model
// some 100 times slower, and then the tests use less of it.
var raceEnabled = sync.OnceValue(func() bool {
	info, _ := debug.ReadBuildInfo()
	return info != nil && slices.Contains(info.Settings, debug.BuildSetting{Key: "-race", Value: "true"})
})

// realPath returns the path of the real model, or "".
var realPath = sync.OnceValue(func() string {
	if path := os.Getenv("VIENEU_TEST_GGUF"); path != "" {
		return path
	}
	return firstExisting(filepath.Join("..", "..", ".scratch", "vieneu-app", "engine", "q8.gguf"),
		filepath.Join(assets.DefaultHome(), "vieneu-v3-turbo-q8_0.gguf"))
})

var realFile = sync.OnceValues(func() (*gguf.File, error) { return gguf.Load(realPath()) })

func realCodec(t testing.TB, pool *kernels.Pool) *Codec {
	t.Helper()
	if realPath() == "" {
		t.Skip(needModel)
	}
	t.Logf("model: %s", realPath())
	f, err := realFile()
	if err != nil {
		t.Fatal(err)
	}
	c, err := Load(f, pool)
	if err != nil {
		t.Fatal(err)
	}
	if c.SampleRate() != 48000 || c.DownsampleRate() != 3840 {
		t.Fatalf("rates %d and %d", c.SampleRate(), c.DownsampleRate())
	}
	return c
}

// readCodes reads a file with a frame of numbers on each line.
func readCodes(t testing.TB, path string) [][16]int32 {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var out [][16]int32
	for line := range strings.Lines(string(raw)) {
		fields := strings.Fields(line)
		if len(fields) == 0 {
			continue
		}
		var frame [16]int32
		if len(fields) != 16 {
			t.Fatalf("%s: a line has %d numbers", path, len(fields))
		}
		for i, s := range fields {
			if _, err := fmt.Sscan(s, &frame[i]); err != nil {
				t.Fatalf("%s: %v", path, err)
			}
		}
		out = append(out, frame)
	}
	return out
}

// compare returns the cosine, the largest difference and the ratio of want's
// power to that of the error in dB.
func compare(got, want []float32) (cosine, maxErr, snr float64) {
	var gg, ww, gw, ee float64
	for i := range want {
		g, w := float64(got[i]), float64(want[i])
		gg += float64(g * g)
		ww += float64(w * w)
		gw += float64(g * w)
		ee += float64((g - w) * (g - w))
		maxErr = max(maxErr, math.Abs(g-w))
	}
	return gw / math.Sqrt(gg*ww), maxErr, 10 * math.Log10(ww/ee)
}

// wantNoClicks checks that the samples do not jump more where chunks meet than
// they do elsewhere.
func wantNoClicks(t *testing.T, x []float32, chunk int) {
	t.Helper()
	var inside, edge float64
	for i := 1; i < len(x); i++ {
		d := math.Abs(float64(x[i] - x[i-1]))
		if i%chunk == 0 {
			edge = max(edge, d)
		} else {
			inside = max(inside, d)
		}
	}
	if edge > inside {
		t.Errorf("jump of %.3g between chunks, at most %.3g inside", edge, inside)
	}
}

func TestMOSSDecodeFullAndStreamParity(t *testing.T) {
	c := realCodec(t, newPool(t, 0))
	voice := filepath.Join("voices", "xuan_vinh", "ref_codes.txt")
	path := firstExisting(filepath.Join("..", "..", ".scratch", "vieneu-app", "engine", voice), filepath.Join(assets.DefaultHome(), voice))
	if dir := os.Getenv("VIENEU_TEST_VOICES"); dir != "" {
		path = filepath.Join(dir, "xuan_vinh", "ref_codes.txt")
	}
	if path == "" {
		t.Skip("no voices: set VIENEU_TEST_VOICES, or put them in .scratch/vieneu-app/engine/voices or in the cache with `vieneu download`")
	}
	codes := readCodes(t, path)
	full, err := c.DecodeFull(codes)
	if err != nil || len(full) != len(codes)*3840 {
		t.Fatalf("%d samples for %d frames, error %v", len(full), len(codes), err)
	}
	for _, v := range full {
		if v-v != 0 {
			t.Fatal("a sample is not finite")
		}
	}
	chunks := []int{1, 3, 8}
	if raceEnabled() {
		chunks = chunks[2:]
	}
	for _, n := range chunks {
		got := inChunks(t, c.NewStreamDecoder(), codes, n)
		cosine, maxErr, _ := compare(got, full)
		t.Logf("chunks of %d frames against DecodeFull: cosine %.9f, max error %.2g", n, cosine, maxErr)
		if !(cosine >= 0.999) {
			t.Errorf("chunks of %d frames: cosine %v", n, cosine)
		}
		wantNoClicks(t, got, n*3840)
	}
	back, err := c.Encode(full)
	if err != nil || len(back) != len(codes) {
		t.Fatalf("%d frames, error %v", len(back), err)
	}
	same := 0
	for i := range back {
		for q, v := range back[i] {
			if v < 0 || v >= 1024 {
				t.Errorf("frame %d, codebook %d: code %d", i, q, v)
			}
		}
		if back[i][0] == codes[i][0] {
			same++
		}
	}
	t.Logf("%d of %d first codes survive decoding and encoding", same, len(codes))
}

// TestONNXReference compares with the official ONNX export of the codec, which
// has F32 weights where the GGUF file has F16.
func TestONNXReference(t *testing.T) {
	dir := os.Getenv("VIENEU_TEST_MOSS_REF")
	if dir == "" {
		t.Skip("no reference: set VIENEU_TEST_MOSS_REF to a directory with the output of the ONNX export")
	}
	c := realCodec(t, newPool(t, 0))
	read := func(name string) []float32 {
		b, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			t.Fatal(err)
		}
		return f32s(b)
	}
	names, chunks := []string{"xuan_vinh", "doan_trang", "long"}, []int{0, 1, 3, 8, 25} // 0 for DecodeFull
	if raceEnabled() {
		names, chunks = names[:1], chunks[:1]
	}
	for _, name := range names {
		codes, want := readCodes(t, filepath.Join(dir, name+".codes")), read(name+".f32")
		for _, n := range chunks {
			var got []float32
			what := "DecodeFull"
			if n > 0 {
				what = fmt.Sprintf("chunks of %d", n)
				got = inChunks(t, c.NewStreamDecoder(), codes, n)
			} else {
				var err error
				if got, err = c.DecodeFull(codes); err != nil {
					t.Fatal(err)
				}
			}
			if len(got) != len(want) {
				t.Fatalf("%s, %s: %d samples, want %d", name, what, len(got), len(want))
			}
			cosine, maxErr, snr := compare(got, want)
			t.Logf("%s (%d frames), %s: cosine %.8f, max error %.2g, SNR %.1f dB", name, len(codes), what, cosine, maxErr, snr)
			if !(cosine >= 0.999) {
				t.Errorf("%s, %s: cosine %v", name, what, cosine)
			}
		}

		in, wantCodes := read(name+".in.f32"), readCodes(t, filepath.Join(dir, name+".enc.codes"))
		got, err := c.Encode(in)
		if err != nil || len(got) != (len(in)+3839)/3840 || len(wantCodes) < len(got) {
			t.Fatalf("%s: %d frames from %d samples, reference %d, error %v", name, len(got), len(in), len(wantCodes), err)
		}
		// The rounding of the weights flips a few codes, mostly late ones, and
		// then those that follow in the same frame.
		for _, c := range []struct {
			books int
			floor float64
		}{{1, 0.9}, {4, 0.95}, {8, 0.93}, {16, 0.9}} {
			same := 0
			for i := range got {
				for q := range c.books {
					if got[i][q] == wantCodes[i][q] {
						same++
					}
				}
			}
			rate := float64(same) / float64(c.books*len(got))
			t.Logf("%s (%d frames), Encode: %.1f%% of the first %d codebooks' codes match", name, len(got), 100*rate, c.books)
			if rate < c.floor {
				t.Errorf("%s: %.3f of the first %d codebooks' codes match, want %v", name, rate, c.books, c.floor)
			}
		}
	}
}

// BenchmarkLoad also reports the memory that a codec and a StreamDecoder hold.
func BenchmarkLoad(b *testing.B) {
	realCodec(b, nil)
	f, _ := realFile()
	heap := func() float64 {
		runtime.GC()
		var m runtime.MemStats
		runtime.ReadMemStats(&m)
		return float64(m.HeapAlloc) / (1 << 20)
	}
	before := heap()
	var c *Codec
	for b.Loop() {
		var err error
		if c, err = Load(f, nil); err != nil {
			b.Fatal(err)
		}
	}
	codec := heap() - before
	sd := c.NewStreamDecoder()
	b.ReportMetric(codec, "MiB-codec")
	b.ReportMetric(heap()-before-codec, "MiB-stream")
	runtime.KeepAlive(c)
	runtime.KeepAlive(sd)
}

func benchThreads(b *testing.B, frames int, run func(b *testing.B, c *Codec)) {
	for _, threads := range []int{1, 4, 0} {
		pool := newPool(b, threads)
		name := fmt.Sprintf("threads=%d", threads)
		if threads == 0 {
			name = fmt.Sprintf("default=%d", pool.Threads())
		}
		b.Run(name, func(b *testing.B) {
			c := realCodec(b, pool)
			b.ReportAllocs()
			run(b, c)
			seconds := float64(frames) * 3840 / 48000
			b.ReportMetric(b.Elapsed().Seconds()/float64(b.N)/seconds, "RTF")
		})
	}
}

// benchStream decodes chunks with full attention windows.
func benchStream(b *testing.B, frames int) {
	codes := randomCodes(150, 1024)
	benchThreads(b, frames, func(b *testing.B, c *Codec) {
		sd := c.NewStreamDecoder()
		inChunks(b, sd, codes, 25)
		for i := 0; b.Loop(); i++ {
			if _, err := sd.DecodeChunk(codes[i%5*25:][:frames]); err != nil {
				b.Fatal(err)
			}
		}
	})
}

func BenchmarkDecode25Frames(b *testing.B) { benchStream(b, 25) }
func BenchmarkDecodeStream8(b *testing.B)  { benchStream(b, 8) }

// BenchmarkDecodeFull15s decodes an utterance of 15 s, state included.
func BenchmarkDecodeFull15s(b *testing.B) {
	codes := randomCodes(188, 1024)
	benchThreads(b, len(codes), func(b *testing.B, c *Codec) {
		for b.Loop() {
			if _, err := c.DecodeFull(codes); err != nil {
				b.Fatal(err)
			}
		}
	})
}

// BenchmarkEncode encodes the longest input, 8 s.
func BenchmarkEncode(b *testing.B) {
	benchThreads(b, 100, func(b *testing.B, c *Codec) {
		audio, err := c.DecodeFull(randomCodes(100, 1024))
		if err != nil {
			b.Fatal(err)
		}
		for b.Loop() {
			if _, err := c.Encode(audio); err != nil {
				b.Fatal(err)
			}
		}
	})
}
