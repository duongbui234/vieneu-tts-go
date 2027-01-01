package v3turbo

import (
	"cmp"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"hash/crc32"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"runtime/debug"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/duongbui234/vieneu-tts-go/internal/assets"
	"github.com/duongbui234/vieneu-tts-go/internal/audio"
	"github.com/duongbui234/vieneu-tts-go/internal/g2p"
	"github.com/duongbui234/vieneu-tts-go/internal/gguf"
	"github.com/duongbui234/vieneu-tts-go/internal/kernels"
	"github.com/duongbui234/vieneu-tts-go/internal/moss"
)

// The tiny model has made-up weights, which testdata/golden.py computes with the
// same formulas, and the real tokenizer.

const tinyVocab = 32 // codes of a codebook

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

// tinyTensor makes the named tensor, in BF16 or, if it is a matrix of a q8 model,
// in Q8_0.
func tinyTensor(name string, q8 bool, shape ...int) *gguf.Tensor {
	t := &gguf.Tensor{Name: tensorPrefix + name, Shape: shape, GGMLType: gguf.TypeBF16}
	values := mix(name, t.NumElems())
	norm := strings.Contains(name, "norm") || strings.HasPrefix(name, "xvec_proj.1")
	if q8 && !norm && len(shape) == 2 {
		t.GGMLType = gguf.TypeQ8_0
		for i, s := range mix(name+"#", len(values)/32) {
			// (1 + s%8) / 4096 in F16
			bits := math.Float32bits(float32(1+s%8) / 4096)
			t.Data = binary.LittleEndian.AppendUint16(t.Data, uint16(bits>>23-112)<<10|uint16(bits>>13)&0x3ff)
			for _, v := range values[32*i:][:32] {
				t.Data = append(t.Data, byte(int(v%255)-127))
			}
		}
		return t
	}
	for _, x := range values {
		var v float32
		switch {
		case norm && strings.HasSuffix(name, "bias"):
			v = (float32(x%128) - 64) / 128
		case norm:
			v = 1 + (float32(x%128)-64)/128
		default:
			v = (float32(x%129) - 64) / 256
		}
		bits := math.Float32bits(v)
		if bits&0xffff != 0 {
			panic(fmt.Sprintf("%v is not exact in BF16", v))
		}
		t.Data = binary.LittleEndian.AppendUint16(t.Data, uint16(bits>>16))
	}
	return t
}

func readTestdata(t testing.TB, name string) []byte {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", name))
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func readJSON(t testing.TB, path string, v any) {
	t.Helper()
	b, err := os.ReadFile(path)
	if err == nil {
		err = json.Unmarshal(b, v)
	}
	if err != nil {
		t.Fatalf("%s: %v", path, err)
	}
}

// tinyFile makes a GGUF file with the tiny model, after the edits old, new, ...
// of its config.
func tinyFile(t testing.TB, q8 bool, edits ...string) *gguf.File {
	t.Helper()
	raw := readTestdata(t, "tiny_config.json")
	if len(edits) > 0 {
		for i := 0; i < len(edits); i += 2 {
			if !strings.Contains(string(raw), edits[i]) {
				t.Fatalf("the config has no %s", edits[i])
			}
		}
		raw = []byte(strings.NewReplacer(edits...).Replace(string(raw)))
	}
	f := &gguf.File{Tensors: map[string]*gguf.Tensor{}, EmbeddedFiles: map[string][]byte{
		configFile: raw, tokenizerFile: readTestdata(t, "tokenizer.json"),
	}}
	add := func(name string, shape ...int) {
		tensor := tinyTensor(name+".weight", q8, shape...)
		f.Tensors[tensor.Name] = tensor
	}
	const h, heads, kv, hd = 64, 4, 2, 24
	add("text_embeddings", 419, h)
	for i := range 16 {
		add(fmt.Sprintf("audio_embeddings.%d", i), tinyVocab, h)
	}
	add("xvec_proj.0", h, 32)
	add("xvec_proj.1", h)
	for _, name := range []string{"xvec_proj.0.bias", "xvec_proj.1.bias"} {
		f.Tensors[tensorPrefix+name] = tinyTensor(name, q8, h)
	}
	for i := range 3 {
		p := fmt.Sprintf("semantic_backbone.layers.%d.", i)
		add(p+"input_layernorm", h)
		add(p+"post_attention_layernorm", h)
		add(p+"self_attn.q_norm", hd)
		add(p+"self_attn.k_norm", hd)
		add(p+"self_attn.q_proj", heads*hd, h)
		add(p+"self_attn.k_proj", kv*hd, h)
		add(p+"self_attn.v_proj", kv*hd, h)
		add(p+"self_attn.o_proj", h, heads*hd)
		add(p+"mlp.gate_proj", 96, h)
		add(p+"mlp.up_proj", 96, h)
		add(p+"mlp.down_proj", h, 96)
	}
	add("semantic_backbone.norm", h)
	for i := range 2 {
		p := fmt.Sprintf("acoustic_decoder.layers.%d.", i)
		add(p+"norm1", h)
		add(p+"norm2", h)
		add(p+"attn.q_norm", h/4)
		add(p+"attn.k_norm", h/4)
		add(p+"attn.qkv", 3*h, h)
		add(p+"attn.o_proj", h, h)
		add(p+"ff_gate", 128, h)
		add(p+"ff_up", 128, h)
		add(p+"ff_down", h, 128)
	}
	add("acoustic_decoder.norm", h)
	add("acoustic_decoder.slot_pos_emb", 17, h)
	return f
}

func newPool(t testing.TB, threads int) *kernels.Pool {
	p := kernels.NewPool(threads)
	t.Cleanup(p.Close)
	return p
}

func load(t testing.TB, f *gguf.File, pool *kernels.Pool) *Model {
	t.Helper()
	m, err := Load(f, pool)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func randomCodes(frames int) [][16]int32 {
	out := make([][16]int32, frames)
	for i, x := range mix("codes", 16*frames) {
		out[i/16][i%16] = int32(x % tinyVocab)
	}
	return out
}

// tinyPrompt is the prompt of golden.py.
func tinyPrompt() Prompt {
	p := Prompt{RefCodes: randomCodes(9)}
	for _, x := range mix("tokens", 40) {
		p.TextTokens = append(p.TextTokens, 44+int32(x%375))
	}
	for _, x := range mix("speaker23", 32) {
		p.SpeakerEmb = append(p.SpeakerEmb, (float32(x%129)-64)/64)
	}
	return p
}

// greedy has the sampling options of golden.py, and as many frames unless the
// race detector is on.
func greedy(penalty float32) GenerateOptions {
	opts := GenerateOptions{RepetitionPenalty: penalty, RepWindow: 12, MaxFrames: 30}
	if raceEnabled() {
		opts.MaxFrames = 5
	}
	return opts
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

func wantFrames(t *testing.T, what string, got, want [][16]int32) {
	t.Helper()
	for i := range min(len(got), len(want)) {
		if got[i] != want[i] {
			t.Errorf("%s: frame %d is %v, want %v", what, i, got[i], want[i])
			return
		}
	}
	if len(got) != len(want) {
		t.Errorf("%s: %d frames, want %d", what, len(got), len(want))
	}
}

// stream collects the frames of GenerateFramesStream.
func stream(ctx context.Context, m *Model, p Prompt, opts GenerateOptions) ([][16]int32, error) {
	var out [][16]int32
	err := m.GenerateFramesStream(ctx, p, opts, func(f [16]int32) error {
		out = append(out, f)
		return nil
	})
	return out, err
}

func generate(t *testing.T, m *Model, p Prompt, opts GenerateOptions) [][16]int32 {
	t.Helper()
	frames, err := m.GenerateFrames(context.Background(), p, opts)
	if err != nil {
		t.Fatal(err)
	}
	return frames
}

// Tokenizer.

func tokenizer(t testing.TB) *Tokenizer {
	t.Helper()
	tok, err := LoadTokenizer(readTestdata(t, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

type tokenizerCase struct {
	Text string
	IDs  []int32
}

func wantTokens(t *testing.T, tok *Tokenizer, cases []tokenizerCase) {
	t.Helper()
	for _, c := range cases {
		if got := tok.Encode(c.Text); !slices.Equal(got, c.IDs) {
			t.Errorf("%q: tokens %v, want %v", c.Text, got, c.IDs)
		}
	}
}

// TestTokenizer compares with the official tokenizers library.
func TestTokenizer(t *testing.T) {
	tok := tokenizer(t)
	var cases []tokenizerCase
	readJSON(t, "testdata/tokenizer_cases.json", &cases)
	if len(cases) < 20 {
		t.Fatalf("only %d cases", len(cases))
	}
	wantTokens(t, tok, cases)
	if n := tok.VocabSize(); n != 419 {
		t.Errorf("vocabulary of %d, want 419", n)
	}
	for name, want := range map[string]int32{"<|bos|>": 1, "<|emotion_0|>": 8, "a": 141, "Ġ": 76} {
		if id, ok := tok.TokenID(name); !ok || id != want {
			t.Errorf("TokenID(%q) = %d, %v, want %d", name, id, ok, want)
		}
	}
	if _, ok := tok.TokenID("<|emotion_9|>"); ok {
		t.Error("<|emotion_9|> is a token")
	}
}

// TestTokenizerRoundTrip has texts that no case covers, such as invalid UTF-8.
func TestTokenizerRoundTrip(t *testing.T) {
	t.Parallel()
	tok := tokenizer(t)
	rng := rand.New(rand.NewPCG(1, 2))
	parts := []string{" ", "  ", "\n", "\r", "\t", "\u00a0", "\u2003", "'", "'S", "'ll", "'\u017f", "'rE", "a", "ˈa", "4", "½", ".", "!", "\xff", "\xe1\xbb", "ễ", "t̪", "<", "|", "😀", "\x00"}
	for range 2000 {
		var b strings.Builder
		for range rng.IntN(12) {
			b.WriteString(parts[rng.IntN(len(parts))])
		}
		text := b.String()
		ids := tok.Encode(text)
		for _, id := range ids {
			if id < 0 || int(id) >= tok.VocabSize() {
				t.Fatalf("%q: token %d", text, id)
			}
		}
		if got := tok.decode(ids); got != text {
			t.Fatalf("%q became %q", text, got)
		}
	}
	if got := tok.decode([]int32{-1, 8, 419, math.MaxInt32, 141}); got != "<|emotion_0|>a" {
		t.Errorf("unknown tokens: %q", got)
	}
	// Time must not grow with the square of the length.
	long := strings.Repeat("ˈa", 200_000)
	start := time.Now()
	tok.Encode(long + strings.Repeat(" ", 200_000) + long + "\n" + strings.Repeat("<", 200_000))
	if d := time.Since(start); d > 20*time.Second {
		t.Errorf("1 MB took %v", d)
	}
}

// TestTokenizerKnowsThePhonemes reads the texts of the parity corpus of package g2p.
// The vocabulary has a token for every byte, so nothing is ever unknown. But what is
// no phoneme falls into single bytes, which the model has not learned to say.
func TestTokenizerKnowsThePhonemes(t *testing.T) {
	tok := tokenizer(t)
	var corpus map[string][][3]string // text, normalized, phonemes
	readJSON(t, filepath.Join("..", "g2p", "testdata", "vi_parity_v0131.json"), &corpus)
	cases := slices.Concat(corpus["upstream"], corpus["own"])
	if len(cases) < 2800 {
		t.Fatalf("only %d texts", len(cases))
	}
	unknown := map[rune]string{} // with a text for each
	for _, c := range cases {
		phonemes := c[2]
		ids := tok.Encode(phonemes)
		if got := tok.decode(ids); got != phonemes || slices.Min(append(ids, 0)) < 0 {
			t.Errorf("%q became %q", phonemes, got)
		}
		for _, r := range phonemes {
			if len(tok.Encode(string(r))) != 1 {
				unknown[r] = c[0]
			}
		}
	}
	// sea-g2p has no reading for a single "đ", as in a lone "VNĐ".
	delete(unknown, 'đ')
	for r, text := range unknown {
		t.Errorf("%q in the phonemes of %q is no token", r, text)
	}
}

func TestLoadTokenizerErrors(t *testing.T) {
	valid := string(readTestdata(t, "tokenizer.json"))
	edit := func(edits ...string) string {
		t.Helper()
		for i := 0; i < len(edits); i += 2 {
			if !strings.Contains(valid, edits[i]) {
				t.Fatalf("tokenizer.json has no %s", edits[i])
			}
		}
		return strings.NewReplacer(edits...).Replace(valid)
	}
	// model changes the decoded model.
	model := func(change func(m map[string]any)) string {
		var all map[string]any
		if err := json.Unmarshal([]byte(valid), &all); err != nil {
			t.Fatal(err)
		}
		change(all["model"].(map[string]any))
		b, err := json.Marshal(all)
		if err != nil {
			t.Fatal(err)
		}
		return string(b)
	}
	vocab := func(m map[string]any) map[string]any { return m["vocab"].(map[string]any) }
	merges := func(v ...any) string { return model(func(m map[string]any) { m["merges"] = v }) }

	// Both formats of merges are fine, and so are none.
	pairs, err := LoadTokenizer([]byte(valid))
	if err != nil {
		t.Fatal(err)
	}
	words, err := LoadTokenizer([]byte(model(func(m map[string]any) {
		for i, v := range m["merges"].([]any) {
			p := v.([]any)
			m["merges"].([]any)[i] = p[0].(string) + " " + p[1].(string)
		}
	})))
	if err != nil {
		t.Fatal(err)
	}
	if text := " sˈin ð"; !slices.Equal(words.Encode(text), pairs.Encode(text)) {
		t.Error("the format of the merges makes a difference")
	}
	if _, err := LoadTokenizer([]byte(merges())); err != nil {
		t.Error(err)
	}

	for name, c := range map[string]struct{ raw, want string }{
		"nothing":            {"", "JSON"},
		"no object":          {"[]", "array"},
		"empty":              {"{}", "pre_tokenizer"},
		"another model":      {edit(`"BPE"`, `"Unigram"`), "Unigram"},
		"another split":      {edit(`\\p{N}|`, `\\p{N}{1,3}|`), "pre_tokenizer"},
		"another normalizer": {edit(`"NFC"`, `"NFKC"`), "NFKC"},
		"byte fallback":      {edit(`"byte_fallback": false`, `"byte_fallback": true`), "byte_fallback"},
		"ignored merges":     {edit(`"ignore_merges": false`, `"ignore_merges": true`), "ignore_merges"},
		"stripping token":    {edit(`"lstrip": false`, `"lstrip": true`), "<|pad|>"},
		"added id":           {edit(`"id": 9,`, `"id": 10,`), "<|emotion_1|>"},
		"no added content":   {edit(`"content": "<|bos|>"`, `"content": ""`), "added"},
		"duplicate id":       {model(func(m map[string]any) { vocab(m)["xyz"] = 50 }), "50"},
		"negative id":        {model(func(m map[string]any) { vocab(m)["xyz"] = -1 }), "xyz"},
		"huge id":            {model(func(m map[string]any) { vocab(m)["xyz"] = 1 << 40 }), "xyz"},
		"fractional id":      {model(func(m map[string]any) { vocab(m)["xyz"] = 1.5 }), "vocab"},
		"id of a string":     {model(func(m map[string]any) { vocab(m)["xyz"] = "1" }), "vocab"},
		"missing byte":       {model(func(m map[string]any) { delete(vocab(m), "Ā") }), "byte"},
		"no vocabulary":      {model(func(m map[string]any) { delete(m, "vocab") }), "byte"},
		"merge of one":       {merges([]any{"a"}), "merge 0"},
		"merge of three":     {merges([]any{"a", "b"}, "Ġ a b"), "merge"},
		"merge of numbers":   {merges(7), "merge 0"},
		"null merge":         {merges(nil), "merge 0"},
		"empty merge":        {merges(" "), "merge 0"},
		"unknown part":       {merges("a zzz"), "merge 0"},
		"unknown result":     {merges("a b"), "merge 0"},
		"duplicate merge":    {merges("Ġ a", "Ġ a"), "merge 1"},
	} {
		tok, err := LoadTokenizer([]byte(c.raw))
		if err == nil || tok != nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: tokenizer %v, error %v, want one about %q", name, tok != nil, err, c.want)
		}
	}
}

// TestExpectedFrames has the results of max_expected_frames in core_utils.py of
// vieneu 3.9.2 and of min_expected_frames in VieNeu-TTS-Rust.
func TestExpectedFrames(t *testing.T) {
	for _, c := range []struct {
		phonemes string
		lo, hi   int
	}{
		{"sˈin tʃˈaː2w, ɗˈəɪ lˌaː2 kˈə1w nˈɔɜj ɗˈə2w t̪ˈiɛn kˌuə4 vˈaɪ nˈuː tʃˈa6j hwˈaː2n t̪wˈaː2n bˈa2ŋ ɣˈɔ.", 24, 224},
		{"", 1, 13},
		{"  ", 1, 13},
		{"...", 1, 13},
		{"ɗˈyə6k.", 3, 13},
		{"vˈəŋ", 3, 13},
		{"<en>nˌoʊɾɪfɪkˈeɪʃən</en>", 7, 54},
		{"<en>kɹiːˈeɪt</en> ɹˈeɪdɪˌoʊ", 7, 60},
		{"<|emotion_0|>", 2, 13},
		{"<|emotion_2|> .", 2, 13},
		{"<|emotion_0|> sˈin tʃˈaː2w!", 4, 52},
		{"tʃˈaː2w ˈɛm", 4, 18},
		{"bcd", 3, 13},
		{strings.Repeat("a", 30), 3, 84},
		{"sˈin tʃˈaː2w bˈan ˈəj ˈa", 7, 72},
	} {
		if lo, hi := minExpectedFrames(c.phonemes), maxExpectedFrames(c.phonemes); lo != c.lo || hi != c.hi {
			t.Errorf("%q: %d to %d frames, want %d to %d", c.phonemes, lo, hi, c.lo, c.hi)
		}
	}
}

// Sampler.

func TestSamplerDeterminismAndConstraints(t *testing.T) {
	t.Parallel()
	const vocab = 50
	logits := make([]float32, vocab)
	for i, x := range mix("logits", vocab) {
		logits[i] = (float32(x%4096) - 2048) / 512
	}
	best := int32(0)
	for i, v := range logits {
		if v > logits[best] {
			best = int32(i)
		}
	}
	s := newSampler(vocab)
	// draw returns n codes for the same logits.
	draw := func(opts GenerateOptions, try, n int, history [][16]int32, logits []float32) []int32 {
		s.reset(opts, try)
		out := make([]int32, n)
		for i := range out {
			out[i] = s.next(slices.Clone(logits), 3, history)
		}
		return out
	}
	only := func(what string, codes []int32, want int32) {
		t.Helper()
		if i := slices.IndexFunc(codes, func(c int32) bool { return c != want }); i >= 0 {
			t.Errorf("%s: code %d, want always %d", what, codes[i], want)
		}
	}

	only("temperature 0", draw(GenerateOptions{TopK: 5}, 0, 20, nil, logits), best)
	only("top-k 1", draw(GenerateOptions{Temperature: 1, TopK: 1}, 0, 20, nil, logits), best)
	only("tiny top-p", draw(GenerateOptions{Temperature: 1, TopP: 1e-9}, 0, 20, nil, logits), best)
	only("tiny temperature", draw(GenerateOptions{Temperature: 1e-45}, 0, 20, nil, logits), best)

	opts := GenerateOptions{Temperature: 0.8, TopP: 0.95, TopK: 25, Seed: 7}
	a := draw(opts, 0, 200, nil, logits)
	if !slices.Equal(a, draw(opts, 0, 200, nil, logits)) {
		t.Error("the same seed gives other codes")
	}
	if slices.Equal(a, draw(opts, 1, 200, nil, logits)) {
		t.Error("another try gives the same codes")
	}
	opts.Seed++
	if slices.Equal(a, draw(opts, 0, 200, nil, logits)) {
		t.Error("another seed gives the same codes")
	}

	// probabilities computes what the options mean, in the way of upstream.
	probabilities := func(opts GenerateOptions, logits []float32) []float64 {
		order := make([]int, vocab)
		for i := range order {
			order[i] = i
		}
		slices.SortFunc(order, func(i, j int) int { return -int(math.Copysign(1, float64(logits[i]-logits[j]))) })
		if opts.TopK > 0 {
			order = order[:min(opts.TopK, vocab)]
		}
		total := 0.0
		for _, i := range order {
			total += math.Exp(float64(logits[i]) / float64(opts.Temperature))
		}
		p, before := make([]float64, vocab), 0.0
		for _, i := range order {
			if opts.TopP <= 0 || opts.TopP >= 1 || before < float64(opts.TopP) {
				p[i] = math.Exp(float64(logits[i])/float64(opts.Temperature)) / total
			}
			before += math.Exp(float64(logits[i])/float64(opts.Temperature)) / total
		}
		kept := 0.0
		for _, v := range p {
			kept += v
		}
		for i := range p {
			p[i] /= kept
		}
		return p
	}
	const n = 40_000
	for _, opts := range []GenerateOptions{
		{Temperature: 1}, {Temperature: 2, TopK: 10}, {Temperature: 1, TopP: 0.6}, {Temperature: 0.8, TopK: 25, TopP: 0.95}, {Temperature: 1, TopK: 99, TopP: 1},
	} {
		count := make([]float64, vocab)
		for _, c := range draw(opts, 0, n, nil, logits) {
			count[c]++
		}
		for i, p := range probabilities(opts, logits) {
			if d := math.Abs(count[i] - n*p); d > 5*math.Sqrt(n*p*(1-p))+1e-9 {
				t.Errorf("%+v: code %d came %v times, want about %.0f", opts, i, count[i], n*p)
			}
		}
	}

	// The penalty makes recent codes of this codebook less likely, whatever the
	// sign of their logits.
	history := make([][16]int32, 30)
	for i := range history {
		history[i] = [16]int32{best, best, best, 0, best} // codebook 3 has code 0
	}
	history[10][3] = best
	for _, shift := range []float32{0, -10} { // all logits are negative with -10
		shifted := slices.Clone(logits)
		for i := range shifted {
			shifted[i] += shift
		}
		rate := func(window int, penalty float32) float64 {
			hits := 0
			for _, c := range draw(GenerateOptions{Temperature: 1, RepWindow: window, RepetitionPenalty: penalty}, 0, 4000, history, shifted) {
				if c == best {
					hits++
				}
			}
			return float64(hits) / 4000
		}
		plain := rate(0, 1)
		for _, c := range []struct {
			window  int
			penalty float32
			less    bool
		}{{0, 1.5, true}, {20, 1.5, true}, {19, 1.5, false}, {0, 0, false}, {0, -1, false}, {0, float32(math.NaN()), false}} {
			if got := rate(c.window, c.penalty); (got < plain*0.8) != c.less || !c.less && math.Abs(got-plain) > 0.03 {
				t.Errorf("shift %v, window %d, penalty %v: probability %.3f, without penalty %.3f", shift, c.window, c.penalty, got, plain)
			}
		}
	}
	last := [][16]int32{{3: 1}}
	only("penalty at temperature 0", draw(GenerateOptions{RepetitionPenalty: 2}, 0, 1, last, []float32{1, 3, 2}), 2)
	only("penalty of a negative logit", draw(GenerateOptions{RepetitionPenalty: 2}, 0, 1, last, []float32{-4, -2, -3}), 2)

	// Broken logits give some code.
	nan, inf := float32(math.NaN()), float32(math.Inf(1))
	for name, c := range map[string]struct {
		logits []float32
		want   int32 // -1 for any
	}{
		"all NaN":      {[]float32{nan, nan, nan}, 0},
		"some NaN":     {[]float32{nan, -5, nan}, 1},
		"all -Inf":     {[]float32{-inf, -inf}, 0},
		"one finite":   {[]float32{-inf, -inf, 3}, 2},
		"+Inf":         {[]float32{1, 2, inf}, 2},
		"NaN and Inf":  {[]float32{nan, -inf, inf}, 2},
		"extreme":      {[]float32{-math.MaxFloat32, math.MaxFloat32}, 1},
		"equal":        {[]float32{2, 2, 2}, -1},
		"single value": {[]float32{2}, 0},
	} {
		for _, opts := range []GenerateOptions{{}, {Temperature: 1}, {Temperature: 1e-40, TopK: 2, TopP: 0.5}, {Temperature: inf}, {Temperature: nan, TopP: nan}} {
			got := draw(opts, 0, 1, nil, c.logits)[0]
			if got < 0 || int(got) >= len(c.logits) || c.want >= 0 && got != c.want && !math.IsInf(float64(opts.Temperature), 1) {
				t.Errorf("%s with %+v: code %d, want %d", name, opts, got, c.want)
			}
		}
	}
}

// The tiny model. The golden file pins the whole computation to an independent
// implementation.

func TestGolden(t *testing.T) {
	t.Parallel()
	var golden map[string]struct {
		Semantic, Slot0   []float32
		Frames, Penalized [][16]int32
	}
	readJSON(t, "testdata/golden.json", &golden)
	if len(golden) != 2 {
		t.Fatalf("%d models", len(golden))
	}
	for kind, want := range golden {
		var first [2][]float32
		for _, threads := range []int{0, 1, 3} {
			if threads == 1 && raceEnabled() {
				continue
			}
			var pool *kernels.Pool // nil for 0
			if threads > 0 {
				pool = newPool(t, threads)
			}
			what := fmt.Sprintf("%s with %d threads, ", kind, threads)
			m := load(t, tinyFile(t, kind == "q8"), pool)
			p := tinyPrompt()
			semantic, slot0, err := m.PrefillAndFirstLogits(p, greedy(1))
			if err != nil {
				t.Fatal(err)
			}
			wantClose(t, what+"semantic logits", semantic, want.Semantic, 2e-5)
			wantClose(t, what+"codebook 0 logits", slot0, want.Slot0, 2e-5)
			if first[0] == nil {
				first = [2][]float32{semantic, slot0}
			} else if !slices.Equal(semantic, first[0]) || !slices.Equal(slot0, first[1]) {
				t.Errorf("%slogits differ from those with one thread", what)
			}
			for penalty, frames := range map[float32][][16]int32{1: want.Frames, 1.3: want.Penalized} {
				wantFrames(t, fmt.Sprintf("%spenalty %v", what, penalty), generate(t, m, p, greedy(penalty)), frames[:greedy(1).MaxFrames])
				got, err := stream(context.Background(), m, p, greedy(penalty))
				if err != nil {
					t.Fatal(err)
				}
				wantFrames(t, fmt.Sprintf("%spenalty %v, stream", what, penalty), got, frames[:greedy(1).MaxFrames])
			}
		}
	}
}

func TestPrefillMatchesTokenByToken(t *testing.T) {
	t.Parallel()
	codes := randomCodes(130)
	var rows []row
	for i := range 130 {
		r := row{token: int32(44 + i%300)}
		if i%3 == 0 {
			r.codes = &codes[i]
		}
		rows = append(rows, r)
	}
	for _, q8 := range []bool{true, false} {
		batched, single := load(t, tinyFile(t, q8), newPool(t, 2)), load(t, tinyFile(t, q8), nil)
		for _, n := range []int{1, 63, 64, 65, 130} {
			if err := batched.prefill(context.Background(), rows[:n], maxBatch); err != nil {
				t.Fatal(err)
			}
			if err := single.prefill(context.Background(), rows[:n], 1); err != nil {
				t.Fatal(err)
			}
			what := fmt.Sprintf("q8 %v, %d rows: ", q8, n)
			wantClose(t, what+"hidden state", batched.hidden, single.hidden, 1e-4)
			a, b := batched.backbone, single.backbone
			if a.pos != n || b.pos != n {
				t.Errorf("%sthe caches have %d and %d positions", what, a.pos, b.pos)
			}
			for i := range a.caches {
				for h := range a.kvHeads {
					at, size := h*a.maxPos*a.headDim, n*a.headDim
					wantClose(t, what+"keys", a.caches[i].keys[at:][:size], b.caches[i].keys[at:][:size], 1e-4)
					wantClose(t, what+"values", a.caches[i].values[at:][:size], b.caches[i].values[at:][:size], 1e-4)
				}
			}
		}
	}
}

// endingModel returns a tiny model for which the first frame of a prompt ends the
// speech if ends is true, and probably none if it is false.
func endingModel(t *testing.T, p Prompt, ends bool) *Model {
	t.Helper()
	m := load(t, tinyFile(t, true), nil)
	semantic, _, err := m.PrefillAndFirstLogits(p, GenerateOptions{})
	if err != nil {
		t.Fatal(err)
	}
	end := argmax(semantic)
	if !ends {
		for i := range semantic {
			semantic[i] = -semantic[i]
		}
		end = argmax(semantic)
	}
	return load(t, tinyFile(t, true, `"speech_generation_end_token_id": 6`, fmt.Sprintf(`"speech_generation_end_token_id": %d`, end)), nil)
}

func sampling(maxFrames int) GenerateOptions {
	opts := DefaultGenerateOptions()
	opts.MaxFrames, opts.Seed = maxFrames, 5
	return opts
}

func TestDefaultOptions(t *testing.T) {
	want := GenerateOptions{Temperature: 0.8, TopP: 0.95, RepetitionPenalty: 1.2, TopK: 25, RepWindow: 64, MaxFrames: 300}
	if got := DefaultGenerateOptions(); got != want {
		t.Errorf("%+v, want %+v", got, want)
	}
}

// looks returns how often GenerateFrames looks at its context: once for the call,
// for each batch of the prompt and for each frame of each take.
func looks(t *testing.T, m *Model, p Prompt, opts GenerateOptions) int {
	t.Helper()
	const many = 1 << 20
	ctx := &countdown{context.Background(), many}
	if _, err := m.GenerateFrames(ctx, p, opts); err != nil {
		t.Fatal(err)
	}
	return many - ctx.left
}

func TestRetries(t *testing.T) {
	t.Parallel()
	ctx, p := context.Background(), tinyPrompt()
	p.TextTokens = tokenizer(t).Encode("sˈin tʃˈaː2w")
	const lo, hi = 4, 18 // frames that this text can have

	// Each take ends with its first frame, and the first one is kept.
	m := endingModel(t, p, true)
	opts := sampling(30)
	got := generate(t, m, p, opts)
	s, err := m.start(ctx, p, opts)
	if err != nil {
		t.Fatal(err)
	}
	var takes [maxTries][][16]int32
	for try := range takes {
		frames, ended, err := m.take(ctx, s, try, 0, nil)
		if err != nil || !ended || len(frames) != 1 {
			t.Fatalf("take %d has %d frames, ended %v, error %v", try, len(frames), ended, err)
		}
		takes[try] = slices.Clone(frames)
	}
	m.release()
	if takes[0][0] == takes[1][0] || takes[1][0] == takes[2][0] {
		t.Error("the tries give the same frames")
	}
	wantFrames(t, "short takes", got, takes[0])
	// An early end stands without sampling, also in a stream, which otherwise
	// goes on until the minimum.
	if frames := generate(t, m, p, greedy(1)); len(frames) != 1 {
		t.Errorf("greedy: %d frames, want 1", len(frames))
	}
	if looks := looks(t, m, p, greedy(1)); looks != 2+1 {
		t.Errorf("greedy: %d looks at the context, want 3 for the only frame", looks)
	}
	if frames, err := stream(ctx, m, p, greedy(1)); err != nil || len(frames) != 1 {
		t.Errorf("greedy stream: %d frames, error %v, want 1", len(frames), err)
	}
	if looks := looks(t, m, p, sampling(2)); looks != 2+3 {
		t.Errorf("three takes that end too early: %d looks at the context, want 5", looks)
	}
	if frames, err := stream(ctx, m, p, opts); err != nil || len(frames) < lo {
		t.Errorf("stream: %d frames, error %v, want %d or more", len(frames), err, lo)
	}

	// The maximum length is the smallest of three.
	m = endingModel(t, p, false)
	long := tinyPrompt()
	if n := maxExpectedFrames(m.Tokenizer().decode(long.TextTokens)); n < 100 {
		t.Fatalf("at most %d frames expected", n)
	}
	full := long
	full.RefCodes = randomCodes(180 - 43 - 15)
	for name, c := range map[string]struct {
		p      Prompt
		max    int
		lo, hi int
	}{
		"MaxFrames": {p, 7, lo, 7}, "fewer than the minimum": {p, 2, 2, 2}, "phonemes": {p, 31, lo, hi},
		"no MaxFrames": {p, 0, lo, hi}, "negative MaxFrames": {p, -1, lo, hi}, "positions": {full, 31, 12, 15},
	} {
		s, err := m.start(ctx, c.p, sampling(c.max))
		if err != nil {
			t.Fatal(err)
		}
		m.release()
		if s.minFrames != c.lo || s.maxFrames != c.hi {
			t.Errorf("%s: %d to %d frames, want %d to %d", name, s.minFrames, s.maxFrames, c.lo, c.hi)
		}
	}
	// Only a take that the limit of the text cut is suspect.
	for name, c := range map[string]struct {
		p     Prompt
		max   int
		looks int
	}{
		"MaxFrames": {p, 7, 2 + 7}, "fewer than the minimum": {p, 2, 2 + 2}, "positions": {full, 31, 4 + 15},
		"phonemes": {p, 31, 2 + 3*hi}, "MaxFrames like phonemes": {p, hi, 2 + 3*hi},
	} {
		if looks := looks(t, m, c.p, sampling(c.max)); looks != c.looks {
			t.Errorf("cut by %s: %d looks at the context, want %d", name, looks, c.looks)
		}
	}
	// A take does not depend on the ones before it.
	s, err = m.start(ctx, p, sampling(5))
	if err != nil {
		t.Fatal(err)
	}
	var again [3][][16]int32
	for i, try := range []int{1, 0, 1} {
		frames, _, err := m.take(ctx, s, try, 0, nil)
		if err != nil {
			t.Fatal(err)
		}
		again[i] = slices.Clone(frames)
	}
	m.release()
	wantFrames(t, "the same take again", again[2], again[0])
	if got := generate(t, m, p, sampling(2)); len(got) != 2 {
		t.Errorf("%d frames, want 2", len(got))
	}
	if got, err := stream(ctx, m, full, sampling(0)); err != nil || len(got) != 15 {
		t.Errorf("%d frames up to the last position, error %v, want 15", len(got), err)
	}
}

func TestBetterTake(t *testing.T) {
	s := &session{minFrames: 5, maxFrames: 20, textLimit: true}
	for _, c := range []struct {
		lens  []int
		ended []bool
		want  int
	}{
		{[]int{8}, []bool{true}, 0},
		{[]int{2, 8}, []bool{true, true}, 1},
		{[]int{20, 2, 9}, []bool{false, true, true}, 2},
		{[]int{2, 20, 3}, []bool{true, false, true}, 1}, // the longest of three suspect takes
		{[]int{3, 2, 3}, []bool{true, true, true}, 0},
		{[]int{20, 20, 20}, []bool{false, false, false}, 0},
	} {
		var best choice
		for i, n := range c.lens {
			if best.done() {
				t.Errorf("%+v: take %d is not needed", c, i)
			}
			frames := make([][16]int32, n)
			frames[0][0] = int32(i)
			best.offer(frames, s.plausible(n, c.ended[i]))
		}
		if best.frames[0][0] != int32(c.want) || len(best.frames) != c.lens[c.want] {
			t.Errorf("%+v: take %d with %d frames", c, best.frames[0][0], len(best.frames))
		}
	}
}

func TestStreamCallbackAndCancellation(t *testing.T) {
	t.Parallel()
	m := load(t, tinyFile(t, true), newPool(t, 2))
	p, opts := tinyPrompt(), sampling(8)
	want, err := stream(context.Background(), m, p, opts)
	if err != nil || len(want) != 8 {
		t.Fatalf("%d frames, error %v", len(want), err)
	}
	same := func(what string) {
		t.Helper()
		got, err := stream(context.Background(), m, p, opts)
		if err != nil {
			t.Fatal(err)
		}
		wantFrames(t, what, got, want)
	}
	same("second call")

	// The error of onFrame comes back as it is, and no frame follows it.
	stop := errors.New("stop")
	calls := 0
	err = m.GenerateFramesStream(context.Background(), p, opts, func([16]int32) error {
		if calls++; calls == 4 {
			return stop
		}
		return nil
	})
	if err != stop || calls != 4 {
		t.Errorf("error %v after %d calls", err, calls)
	}
	same("after an error of onFrame")

	ctx, cancel := context.WithCancel(context.Background())
	calls = 0
	err = m.GenerateFramesStream(ctx, p, opts, func([16]int32) error {
		if calls++; calls == 3 {
			cancel()
		}
		return nil
	})
	if err != context.Canceled || calls != 3 {
		t.Errorf("error %v after %d calls", err, calls)
	}
	same("after cancellation")
	if frames, err := m.GenerateFrames(ctx, p, opts); err != context.Canceled || frames != nil {
		t.Errorf("%d frames from a cancelled context, error %v", len(frames), err)
	}

	// Another prompt in between leaves no trace either.
	other := p
	other.TextTokens, other.RefCodes = p.TextTokens[5:], randomCodes(70)
	generate(t, m, other, sampling(3))
	same("after another prompt")

	func() {
		defer func() {
			if recover() == nil {
				t.Error("the panic of onFrame is lost")
			}
		}()
		m.GenerateFramesStream(context.Background(), p, opts, func([16]int32) error { panic("boom") })
	}()
	same("after a panic of onFrame")
}

// countdown is a context that is cancelled after a number of looks at Err.
type countdown struct {
	context.Context
	left int
}

func (c *countdown) Err() error {
	if c.left--; c.left < 0 {
		return context.Canceled
	}
	return nil
}

// TestCancellationPoints cancels at each look at the context, of which there is
// one for each frame and each batch of the prompt.
func TestCancellationPoints(t *testing.T) {
	t.Parallel()
	p, opts := tinyPrompt(), sampling(0)
	p.TextTokens = tokenizer(t).Encode("vˈəŋ") // at most 13 frames
	m := endingModel(t, p, false)
	p.RefCodes = randomCodes(130) // three batches with the text
	want := generate(t, m, p, opts)
	total := looks(t, m, p, opts)
	if total != 1+3+3*13 {
		t.Errorf("the context is checked %d times for 3 batches and 3 tries of 13 frames", total)
	}
	step := 1
	if raceEnabled() {
		step = 7
	}
	for n := 0; n < total; n += step {
		got, err := m.GenerateFrames(&countdown{context.Background(), n}, p, opts)
		if err != context.Canceled || got != nil {
			t.Fatalf("%d looks: %d frames, error %v", n, len(got), err)
		}
	}
	got, err := m.GenerateFrames(&countdown{context.Background(), total}, p, opts)
	if err != nil {
		t.Fatal(err)
	}
	wantFrames(t, "enough looks", got, want)
}

func TestCallsTakeTurns(t *testing.T) {
	t.Parallel()
	m := load(t, tinyFile(t, true), newPool(t, 2))
	p := tinyPrompt()
	var wants [4][][16]int32
	for i := range wants {
		opts := sampling(4)
		opts.Seed = uint64(i)
		wants[i] = generate(t, m, p, opts)
	}
	var wg sync.WaitGroup
	for i, want := range wants {
		wg.Go(func() {
			opts := sampling(4)
			opts.Seed = uint64(i)
			got, err := m.GenerateFrames(context.Background(), p, opts)
			if err != nil {
				t.Error(err)
			}
			wantFrames(t, "concurrent call", got, want)
		})
	}
	wg.Wait()

	// A call that waits for its turn notices that it is cancelled.
	err := m.GenerateFramesStream(context.Background(), p, sampling(5), func([16]int32) error {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Millisecond)
		defer cancel()
		if _, err := m.GenerateFrames(ctx, p, sampling(5)); err != context.DeadlineExceeded {
			return fmt.Errorf("a waiting call gave %v", err)
		}
		return nil
	})
	if err != nil {
		t.Error(err)
	}
}

// TestPanicInStart has a panic before the first frame.
func TestPanicInStart(t *testing.T) {
	t.Parallel()
	pool := newPool(t, 2)
	m := load(t, tinyFile(t, true), pool)
	pool.Close()
	for i := range 2 {
		func() {
			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
			defer cancel()
			defer func() { recover() }()
			_, err := m.GenerateFrames(ctx, tinyPrompt(), sampling(2))
			t.Errorf("call %d with a closed pool: error %v, want a panic", i, err)
		}()
	}
}

// meddler is a context that calls meddle whenever a call looks at it.
type meddler struct {
	context.Context
	meddle func()
}

func (c meddler) Err() error {
	c.meddle()
	return nil
}

// TestPromptIsCopied changes the slices of a prompt while a call runs.
func TestPromptIsCopied(t *testing.T) {
	t.Parallel()
	m := load(t, tinyFile(t, true), nil)
	want := generate(t, m, tinyPrompt(), sampling(3))
	p := tinyPrompt()
	got, err := m.GenerateFrames(meddler{context.Background(), func() {
		clear(p.TextTokens)
		clear(p.RefCodes)
		clear(p.SpeakerEmb)
	}}, p, sampling(3))
	if err != nil {
		t.Fatal(err)
	}
	wantFrames(t, "a prompt that changes", got, want)
}

func TestStyleAndEmotion(t *testing.T) {
	m := load(t, tinyFile(t, true), nil)
	p := tinyPrompt()
	logits := func(p Prompt, opts GenerateOptions) []float32 {
		t.Helper()
		a, b, err := m.PrefillAndFirstLogits(p, opts)
		if err != nil {
			t.Fatal(err)
		}
		return append(a, b...)
	}
	plain := logits(p, GenerateOptions{})
	if !slices.Equal(logits(p, GenerateOptions{StyleID: 16, Temperature: 2, Seed: 3}), plain) {
		t.Error("the default style is not 16, or sampling options matter")
	}
	if slices.Equal(logits(p, GenerateOptions{StyleID: 17}), plain) {
		t.Error("the style does not matter")
	}
	cue := p
	cue.TextTokens = append([]int32{9}, p.TextTokens...)
	if !slices.Equal(logits(p, GenerateOptions{EmotionID: 9}), logits(cue, GenerateOptions{})) {
		t.Error("EmotionID is not the same as a cue at the start of the text")
	}
	for _, opts := range []GenerateOptions{{StyleID: 15}, {StyleID: 26}, {StyleID: -1}, {EmotionID: 7}, {EmotionID: 16}, {EmotionID: -8}} {
		if _, err := m.GenerateFrames(context.Background(), p, opts); err == nil {
			t.Errorf("%+v is accepted", opts)
		}
	}
}

func TestPromptErrors(t *testing.T) {
	t.Parallel()
	m := load(t, tinyFile(t, true), nil)
	ctx := context.Background()
	for name, c := range map[string]struct {
		change func(p *Prompt)
		want   string
	}{
		"no text":          {func(p *Prompt) { p.TextTokens = nil }, "text"},
		"negative token":   {func(p *Prompt) { p.TextTokens = []int32{44, -1} }, "-1"},
		"unknown token":    {func(p *Prompt) { p.TextTokens = []int32{419} }, "419"},
		"negative code":    {func(p *Prompt) { p.RefCodes[3][2] = -1 }, "-1"},
		"unknown code":     {func(p *Prompt) { p.RefCodes[8][15] = tinyVocab }, "32"},
		"no speaker":       {func(p *Prompt) { p.SpeakerEmb = nil }, "speaker"},
		"long speaker":     {func(p *Prompt) { p.SpeakerEmb = make([]float32, 33) }, "speaker"},
		"zero speaker":     {func(p *Prompt) { p.SpeakerEmb = make([]float32, 32) }, "speaker"},
		"NaN in speaker":   {func(p *Prompt) { p.SpeakerEmb[31] = float32(math.NaN()) }, "speaker"},
		"Inf in speaker":   {func(p *Prompt) { p.SpeakerEmb[0] = float32(math.Inf(-1)) }, "speaker"},
		"too many frames":  {func(p *Prompt) { p.RefCodes = randomCodes(180 - 43) }, "180"},
		"too long a text":  {func(p *Prompt) { p.TextTokens = slices.Repeat([]int32{44}, 10_000) }, "180"},
		"many, many codes": {func(p *Prompt) { p.RefCodes = randomCodes(5_000) }, "180"},
	} {
		p := tinyPrompt()
		c.change(&p)
		_, _, err1 := m.PrefillAndFirstLogits(p, GenerateOptions{})
		frames, err2 := m.GenerateFrames(ctx, p, sampling(5))
		_, err3 := stream(ctx, m, p, sampling(5))
		for _, err := range []error{err1, err2, err3} {
			if err == nil || !strings.Contains(err.Error(), c.want) || frames != nil {
				t.Errorf("%s: %d frames, error %v, want one about %q", name, len(frames), err, c.want)
			}
		}
	}
	// The longest prompt leaves room for a frame, and references are optional.
	p := tinyPrompt()
	p.RefCodes = randomCodes(180 - 43 - 1)
	if got := generate(t, m, p, sampling(5)); len(got) != 1 {
		t.Errorf("%d frames after the longest prompt", len(got))
	}
	if room := m.Room(len(p.TextTokens), len(p.RefCodes)); room != 1 {
		t.Errorf("room for %d frames after the longest prompt", room)
	}
	p.RefCodes = nil
	generate(t, m, p, sampling(5))
	for i := range p.SpeakerEmb {
		p.SpeakerEmb[i] = math.MaxFloat32 // overflows
	}
	generate(t, m, p, sampling(5))
}

func TestAllocations(t *testing.T) {
	if raceEnabled() {
		t.Skip("the race detector allocates")
	}
	p := tinyPrompt()
	m := endingModel(t, p, false)
	m2 := load(t, tinyFile(t, false), newPool(t, 2))
	allocs := func(m *Model, frames int) float64 {
		opts := sampling(frames)
		return testing.AllocsPerRun(5, func() {
			if err := m.GenerateFramesStream(context.Background(), p, opts, func([16]int32) error { return nil }); err != nil {
				t.Fatal(err)
			}
		})
	}
	for _, m := range []*Model{m, m2} {
		few, many := allocs(m, 2), allocs(m, 12)
		if many > few+5 { // something else can allocate meanwhile
			t.Errorf("%v allocations for 2 frames, %v for 12", few, many)
		}
	}
}

// floats counts the float32 values in the slices that v leads to, except in
// weights.
func floats(v reflect.Value) int {
	n := 0
	switch v.Kind() {
	case reflect.Pointer:
		if t := v.Type(); t != reflect.TypeFor[*kernels.Pool]() && t != reflect.TypeFor[*gguf.Q8Matrix]() && !v.IsNil() {
			n = floats(v.Elem())
		}
	case reflect.Struct:
		if v.Type() == reflect.TypeFor[layer]() {
			return 0
		}
		for i := range v.NumField() {
			if v.Type().Field(i).Name != "norm" {
				n += floats(v.Field(i))
			}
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

// TestStateSize checks that what Load allows is what the transformers allocate.
func TestStateSize(t *testing.T) {
	const threads = 3
	m := load(t, tinyFile(t, true), newPool(t, threads))
	for name, tr := range map[string]*transformer{"backbone": m.backbone, "acoustic decoder": m.acoustic.transformer} {
		if got, want := floats(reflect.ValueOf(tr)), tr.stateSize(threads); float64(got) != want || got == 0 {
			t.Errorf("the state of the %s has %d values, stateSize is %v", name, got, want)
		}
	}
}

func TestLoadErrors(t *testing.T) {
	t.Parallel()
	// edit replaces texts in the config.
	edit := func(edits ...string) func(t *testing.T, f *gguf.File) {
		return func(t *testing.T, f *gguf.File) { *f = *tinyFile(t, true, edits...) }
	}
	add := func(line string) func(*testing.T, *gguf.File) {
		return edit(`"architectures"`, line+`, "architectures"`)
	}
	drop := func(key string) func(*testing.T, *gguf.File) { return edit(`"`+key+`"`, `"no_`+key+`"`) }
	const (
		qProj = tensorPrefix + "semantic_backbone.layers.1.self_attn.q_proj.weight"
		norm  = tensorPrefix + "acoustic_decoder.layers.1.norm2.weight"
		slots = tensorPrefix + "acoustic_decoder.slot_pos_emb.weight"
	)
	tensor := func(change func(t map[string]*gguf.Tensor)) func(*testing.T, *gguf.File) {
		return func(_ *testing.T, f *gguf.File) { change(f.Tensors) }
	}
	for name, c := range map[string]struct {
		change func(*testing.T, *gguf.File)
		want   string // part of the error
	}{
		"no config":         {func(_ *testing.T, f *gguf.File) { delete(f.EmbeddedFiles, configFile) }, configFile},
		"broken config":     {func(_ *testing.T, f *gguf.File) { f.EmbeddedFiles[configFile] = []byte("{") }, configFile},
		"empty config":      {func(_ *testing.T, f *gguf.File) { f.EmbeddedFiles[configFile] = []byte("{}") }, configFile},
		"null config":       {func(_ *testing.T, f *gguf.File) { f.EmbeddedFiles[configFile] = []byte("null") }, configFile},
		"no tokenizer":      {func(_ *testing.T, f *gguf.File) { delete(f.EmbeddedFiles, tokenizerFile) }, tokenizerFile},
		"broken tokenizer":  {func(_ *testing.T, f *gguf.File) { f.EmbeddedFiles[tokenizerFile] = []byte("{}") }, tokenizerFile},
		"another model":     {edit(`"vieneu_v3"`, `"vieneu_v4"`), "vieneu_v4"},
		"missing tensor":    {tensor(func(m map[string]*gguf.Tensor) { delete(m, qProj) }), qProj},
		"wrong shape":       {tensor(func(m map[string]*gguf.Tensor) { m[qProj].Shape = []int{64, 96} }), qProj},
		"short data":        {tensor(func(m map[string]*gguf.Tensor) { m[qProj].Data = m[qProj].Data[34:] }), qProj},
		"NaN scale":         {tensor(func(m map[string]*gguf.Tensor) { binary.LittleEndian.PutUint16(m[qProj].Data[34:], 0x7e00) }), qProj},
		"Inf scale":         {tensor(func(m map[string]*gguf.Tensor) { binary.LittleEndian.PutUint16(m[slots].Data[34:], 0xfc00) }), slots},
		"NaN in BF16":       {tensor(func(m map[string]*gguf.Tensor) { binary.LittleEndian.PutUint16(m[norm].Data[4:], 0x7fc0) }), norm},
		"own head":          {tensor(func(m map[string]*gguf.Tensor) { m[tensorPrefix+"text_lm_head.weight"] = m[norm] }), "text_lm_head"},
		"own audio head":    {tensor(func(m map[string]*gguf.Tensor) { m[tensorPrefix+"audio_lm_heads.3.weight"] = m[norm] }), "audio_lm_heads"},
		"sampling rate":     {edit(`48000`, `24000`), "audio_sample_rate"},
		"codebooks":         {edit(`"n_vq": 16`, `"n_vq": 8`), "n_vq"},
		"no speaker":        {edit(`"use_speaker_embedding": true`, `"use_speaker_embedding": false`), "use_speaker_embedding"},
		"vocabulary":        {edit(`"text_vocab_size": 419`, `"text_vocab_size": 418`), "text_vocab_size"},
		"wrong vocabulary":  {edit(`"text_vocab_size": 419`, `"text_vocab_size": 420`), "text_embeddings"},
		"audio vocabulary":  {edit(`"audio_vocab_size": 32`, `"audio_vocab_size": 64`), "audio_embeddings"},
		"no hidden size":    {drop("hidden_size"), "hidden_size"},
		"huge hidden size":  {edit(`"hidden_size": 64`, `"hidden_size": 9000000000000000000`), "hidden_size"},
		"hidden size":       {edit(`"hidden_size": 64`, `"hidden_size": 128`), "shape"},
		"fraction":          {edit(`"hidden_size": 64`, `"hidden_size": 64.5`), "hidden_size"},
		"no layers":         {edit(`"num_hidden_layers": 3`, `"num_hidden_layers": 0`), "num_hidden_layers"},
		"missing layer":     {edit(`"num_hidden_layers": 3`, `"num_hidden_layers": 4`), "layers.3."},
		"many layers":       {edit(`"num_hidden_layers": 3`, `"num_hidden_layers": 60000`), "MiB"},
		"all huge":          {edit(`"num_hidden_layers": 3`, `"num_hidden_layers": 65536`, `"head_dim": 24`, `"head_dim": 65536`, `"max_position_embeddings": 180`, `"max_position_embeddings": 65536`, `"num_attention_heads": 4`, `"num_attention_heads": 65536`, `"num_key_value_heads": 2`, `"num_key_value_heads": 65536`), "MiB"},
		"many positions":    {edit(`"max_position_embeddings": 180`, `"max_position_embeddings": 65537`), "max_position_embeddings"},
		"wide local":        {edit(`"local_intermediate_size": 128`, `"local_intermediate_size": 65536`, `"local_num_hidden_layers": 2`, `"local_num_hidden_layers": 1`), "ff_gate"},
		"heads":             {edit(`"num_key_value_heads": 2`, `"num_key_value_heads": 3`), "num_key_value_heads"},
		"more kv heads":     {edit(`"num_key_value_heads": 2`, `"num_key_value_heads": 8`), "num_key_value_heads"},
		"odd head":          {edit(`"head_dim": 24`, `"head_dim": 23`), "head_dim"},
		"local heads":       {edit(`"local_num_attention_heads": 4`, `"local_num_attention_heads": 5`), "local_num_attention_heads"},
		"theta":             {edit(`"rope_theta": 10000.0`, `"rope_theta": 0`), "rope_theta"},
		"no theta":          {drop("rope_theta"), "rope_theta"},
		"eps":               {edit(`1e-06`, `-1`), "rms_norm_eps"},
		"no eps":            {drop("rms_norm_eps"), "rms_norm_eps"},
		"rope type":         {add(`"rope_scaling": {"rope_type": "linear", "factor": 2}`), "rope"},
		"old rope type":     {add(`"rope_scaling": {"type": "yarn"}`), "rope"},
		"rope parameters":   {add(`"rope_parameters": {"rope_type": "llama3"}`), "rope"},
		"other theta":       {add(`"rope_parameters": {"rope_type": "default", "rope_theta": 500}`), "rope"},
		"rotary factor":     {add(`"partial_rotary_factor": 0.5`), "partial_rotary_factor"},
		"bias":              {add(`"attention_bias": true`), "attention_bias"},
		"MLP bias":          {add(`"mlp_bias": true`), "mlp_bias"},
		"sliding window":    {add(`"use_sliding_window": true`), "use_sliding_window"},
		"activation":        {add(`"hidden_act": "gelu"`), "hidden_act"},
		"no start token":    {drop("speech_generation_start_token_id"), "speech_generation_start_token_id"},
		"no style":          {drop("default_style_token_id"), "default_style_token_id"},
		"null token":        {edit(`"audio_ref_slot_token_id": 7`, `"audio_ref_slot_token_id": null`), "audio_ref_slot_token_id"},
		"huge token":        {edit(`"text_prompt_end_token_id": 4`, `"text_prompt_end_token_id": 419`), "text_prompt_end_token_id"},
		"negative token":    {edit(`"text_prompt_end_token_id": 4`, `"text_prompt_end_token_id": -4`), "text_prompt_end_token_id"},
		"huge style":        {edit(`"style_3_token_id": 19`, `"style_3_token_id": 1000`), "style_3_token_id"},
		"emotion of a word": {edit(`"emotion_1_token_id": 9`, `"emotion_1_token_id": "9"`), "emotion_1_token_id"},
	} {
		f := tinyFile(t, true)
		c.change(t, f)
		m, err := Load(f, nil)
		if err == nil || m != nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: model %v, error %v, want one about %q", name, m != nil, err, c.want)
		}
	}

	for _, change := range []func(*testing.T, *gguf.File){
		// What says what is the case anyway.
		add(`"rope_scaling": null, "rope_parameters": {"rope_type": "default", "rope_theta": 10000}, "attention_bias": false, "partial_rotary_factor": 1.0, "hidden_act": "silu"`),
		edit(`"tie_word_embeddings": false`, `"tie_word_embeddings": true`),
		// Another type than that of the matrices that are loaded with it.
		func(t *testing.T, f *gguf.File) {
			f.Tensors[qProj] = tinyTensor(strings.TrimPrefix(qProj, tensorPrefix), false, f.Tensors[qProj].Shape...)
		},
	} {
		f := tinyFile(t, true)
		change(t, f)
		generate(t, load(t, f, nil), tinyPrompt(), sampling(3))
	}
}

func TestPhonemesOfInvalidUTF8(t *testing.T) {
	p := tinyPrompt()
	m := endingModel(t, p, false)
	id, _ := m.Tokenizer().TokenID("ÿ") // the byte 0xff
	p.TextTokens = slices.Repeat([]int32{id}, 20)
	if utf8.ValidString(m.Tokenizer().decode(p.TextTokens)) {
		t.Fatal("the text is valid")
	}
	generate(t, m, p, sampling(5))
}

// Real model.

const (
	needModel  = "no real model: set VIENEU_TEST_GGUF, or put it at .scratch/vieneu-app/engine/q8.gguf or in the cache with `vieneu download`; go test shows this only with -v"
	needVoices = "no voices: set VIENEU_TEST_VOICES, or put them in .scratch/vieneu-app/engine/voices or in the cache with `vieneu download`; go test shows this only with -v"
	needDict   = "no dictionary: set VIENEU_TEST_G2P_DICT, or put it at .scratch/vieneu-app/engine/sea_g2p.bin or in the cache with `vieneu download`"

	// "Xin chào, đây là câu nói đầu tiên của VieNeu chạy hoàn toàn bằng Go."
	sentence = "sˈin tʃˈaː2w, ɗˈəɪ lˌaː2 kˈə1w nˈɔɜj ɗˈə2w t̪ˈiɛn kˌuə4 vˈaɪ nˈuː tʃˈa6j hwˈaː2n t̪wˈaː2n bˈa2ŋ ɣˈɔ."
)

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

// raceEnabled reports whether the race detector is on. It makes the models some
// 100 times slower, and then the tests use less of them.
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

// openReal returns the file of the real model, or skips the test.
func openReal(t testing.TB) *gguf.File {
	t.Helper()
	if realPath() == "" {
		t.Skip(needModel)
	}
	t.Logf("model: %s", realPath())
	f, err := realFile()
	if err != nil {
		t.Fatal(err)
	}
	return f
}

// voicesDir returns the directory of the preset voices, or "".
func voicesDir() string {
	if dir := os.Getenv("VIENEU_TEST_VOICES"); dir != "" {
		return dir
	}
	return firstExisting(filepath.Join("..", "..", ".scratch", "vieneu-app", "engine", "voices"), filepath.Join(assets.DefaultHome(), "voices"))
}

// realPrompt says phonemes with a preset voice, or skips the test.
func realPrompt(t testing.TB, m *Model, voice, phonemes string) Prompt {
	t.Helper()
	dir := voicesDir()
	if dir == "" {
		t.Skip(needVoices)
	}
	p := Prompt{TextTokens: m.Tokenizer().Encode(phonemes)}
	for _, line := range numbers[int32](t, filepath.Join(dir, voice, "ref_codes.txt")) {
		if len(line) != 16 {
			t.Fatalf("%s: a frame of %d codes", voice, len(line))
		}
		p.RefCodes = append(p.RefCodes, [16]int32(line))
	}
	p.SpeakerEmb = slices.Concat(numbers[float32](t, filepath.Join(dir, voice, "speaker.emb.txt"))...)
	return p
}

// numbers reads the numbers of each line that has any.
func numbers[T int32 | float32](t testing.TB, path string) (lines [][]T) {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	for line := range strings.Lines(strings.ReplaceAll(string(raw), ",", " ")) {
		fields := strings.Fields(line)
		if len(fields) == 0 {
			continue
		}
		out := make([]T, len(fields))
		for i, s := range fields {
			if _, err := fmt.Sscan(s, &out[i]); err != nil {
				t.Fatalf("%s: %v", path, err)
			}
		}
		lines = append(lines, out)
	}
	return lines
}

// compare returns the cosine and the largest difference.
func compare(got, want []float32) (cosine, maxErr float64) {
	var gg, ww, gw float64
	for i := range want {
		g, w := float64(got[i]), float64(want[i])
		gg += float64(g * g)
		ww += float64(w * w)
		gw += float64(g * w)
		maxErr = max(maxErr, math.Abs(g-w))
	}
	return gw / math.Sqrt(gg*ww), maxErr
}

func TestTokenizerMatchesEmbeddedGGUF(t *testing.T) {
	f := openReal(t)
	tok, err := LoadTokenizer(f.EmbeddedFiles[tokenizerFile])
	if err != nil {
		t.Fatal(err)
	}
	if n := tok.VocabSize(); n != 419 {
		t.Errorf("vocabulary of %d, want 419", n)
	}
	for name, want := range map[string]int32{"<|bos|>": 1, "<|emotion_0|>": 8} {
		if id, ok := tok.TokenID(name); !ok || id != want {
			t.Errorf("TokenID(%q) = %d, %v, want %d", name, id, ok, want)
		}
	}
	paths := []string{"testdata/tokenizer_cases.json"}
	if dir := os.Getenv("VIENEU_TEST_V3_REF"); dir != "" {
		paths = append(paths, filepath.Join(dir, "tokenizer.json"))
	}
	for _, path := range paths {
		var cases []tokenizerCase
		readJSON(t, path, &cases)
		// The tokenizer expects NFC, and so skips texts with these accents apart.
		cases = slices.DeleteFunc(cases, func(c tokenizerCase) bool {
			return strings.ContainsAny(c.Text, "\u0300\u0301\u0302\u0303\u0306\u0309\u031b\u0323")
		})
		wantTokens(t, tok, cases)
		t.Logf("%s: %d texts", path, len(cases))
	}
}

// referenceCase has the results of the float64 model that README.md describes,
// for greedy frames without and with a penalty of 1.2 for 64 frames.
type referenceCase struct {
	Name, Phonemes, Voice string
	Tokens                []int32
	Semantic, Slot0       []float32
	Frames, Penalized     [][16]int32
}

func wantReference(t *testing.T, m *Model, what string, cases []referenceCase) {
	t.Helper()
	for _, c := range cases {
		p := realPrompt(t, m, c.Voice, c.Phonemes)
		if !slices.Equal(p.TextTokens, c.Tokens) {
			t.Errorf("%s, %s: tokens %v, want %v", what, c.Name, p.TextTokens, c.Tokens)
		}
		semantic, slot0, err := m.PrefillAndFirstLogits(p, GenerateOptions{})
		if err != nil {
			t.Fatal(err)
		}
		for _, l := range []struct {
			name      string
			got, want []float32
		}{{"semantic", semantic, c.Semantic}, {"codebook 0", slot0, c.Slot0}} {
			if len(l.got) != len(l.want) {
				t.Fatalf("%s, %s: %d %s logits, want %d", what, c.Name, len(l.got), l.name, len(l.want))
			}
			cosine, maxErr := compare(l.got, l.want)
			t.Logf("%s, %s: %s logits: cosine %.10f, max abs error %.2g", what, c.Name, l.name, cosine, maxErr)
			if !(cosine >= 0.9999) {
				t.Errorf("%s, %s: %s logits: cosine %v", what, c.Name, l.name, cosine)
			}
		}
		for _, g := range []struct {
			penalty float32
			want    [][16]int32
		}{{1, c.Frames}, {1.2, c.Penalized}} {
			got := generate(t, m, p, GenerateOptions{RepetitionPenalty: g.penalty, RepWindow: 64, MaxFrames: len(g.want)})
			name := fmt.Sprintf("%s, %s, penalty %v", what, c.Name, g.penalty)
			wantFrames(t, name, got, g.want)
			t.Logf("%s: %d greedy frames equal: %v", name, len(got), slices.Equal(got, g.want))
		}
	}
}

// TestReference compares with references for more sentences and for the BF16
// file, which are too large for testdata.
func TestReference(t *testing.T) {
	dir := os.Getenv("VIENEU_TEST_V3_REF")
	if dir == "" {
		t.Skip("no reference: set VIENEU_TEST_V3_REF to a directory with q8.json and bf16.json of the reference model")
	}
	if raceEnabled() {
		t.Skip("too slow with the race detector")
	}
	compared := false
	for _, kind := range []string{"q8", "bf16"} {
		path := realPath()
		if kind == "bf16" {
			path = os.Getenv("VIENEU_TEST_BF16_GGUF")
		}
		if path == "" {
			t.Logf("no %s model", kind)
			continue
		}
		var cases []referenceCase
		file := filepath.Join(dir, kind+".json")
		readJSON(t, file, &cases)
		if len(cases) == 0 {
			t.Fatalf("%s has no cases", file)
		}
		f, err := gguf.Load(path)
		if err != nil {
			t.Fatal(err)
		}
		wantReference(t, load(t, f, newPool(t, 0)), kind, cases)
		compared = true
	}
	if !compared {
		t.Skip(needModel)
	}
}

func seconds(samples int) float64 { return float64(samples) / 48000 }

// speech is the whole pipeline from phonemes to audio.
type speech struct {
	m      *Model
	codec  *moss.Codec
	stream *moss.StreamDecoder
	prompt Prompt
	opts   GenerateOptions
}

func newSpeech(t testing.TB, pool *kernels.Pool, voice, phonemes string) *speech {
	t.Helper()
	f := openReal(t)
	m := load(t, f, pool)
	codec, err := moss.Load(f, pool)
	if err != nil {
		t.Fatal(err)
	}
	opts := DefaultGenerateOptions()
	opts.Seed = 1
	return &speech{m, codec, codec.NewStreamDecoder(), realPrompt(t, m, voice, phonemes), opts}
}

func (s *speech) offline(t testing.TB) []float32 {
	t.Helper()
	frames, err := s.m.GenerateFrames(context.Background(), s.prompt, s.opts)
	if err != nil {
		t.Fatal(err)
	}
	audio, err := s.codec.DecodeFull(frames)
	if err != nil {
		t.Fatal(err)
	}
	return audio
}

// streamTimes tells how a stream went. A listener who starts with the first
// audio waits for the rest up to gap, which is negative if it always came early.
type streamTimes struct{ first, total, gap time.Duration }

// streamed decodes the frames in chunks whose size grows with the lead over the
// listener, as the official package does.
func (s *speech) streamed(t testing.TB) ([]float32, streamTimes) {
	t.Helper()
	s.stream.Reset()
	var audio []float32
	var chunk [][16]int32
	start := time.Now()
	times := streamTimes{gap: math.MinInt64}
	size := func() int {
		lead := seconds(len(audio)) - (time.Since(start) - times.first).Seconds()
		switch {
		case len(audio) == 0 || lead < 0.20:
			return 4
		case lead < 0.55:
			return 6
		case lead < 1.10:
			return 8
		}
		return 25
	}
	flush := func() error {
		out, err := s.stream.DecodeChunk(chunk)
		now := time.Since(start)
		if len(audio) == 0 {
			times.first = now
		} else {
			times.gap = max(times.gap, now-times.first-time.Duration(seconds(len(audio))*1e9))
		}
		audio, chunk = append(audio, out...), chunk[:0]
		return err
	}
	err := s.m.GenerateFramesStream(context.Background(), s.prompt, s.opts, func(f [16]int32) error {
		if chunk = append(chunk, f); len(chunk) < size() {
			return nil
		}
		return flush()
	})
	if err == nil && len(chunk) > 0 {
		err = flush()
	}
	if err != nil {
		t.Fatal(err)
	}
	times.total = time.Since(start)
	return audio, times
}

// wantSpeech checks that the audio of sentence is plausible.
func wantSpeech(t *testing.T, what string, audio []float32) {
	t.Helper()
	power := 0.0
	for _, v := range audio {
		if v-v != 0 {
			t.Fatalf("%s: a sample is not finite", what)
		}
		power += float64(v) * float64(v)
	}
	rms := math.Sqrt(power / float64(max(1, len(audio))))
	t.Logf("%s: %.2f s of audio, RMS %.3f", what, seconds(len(audio)), rms)
	if s := seconds(len(audio)); s < 2 || s > 9 {
		t.Errorf("%s: %.2f s long", what, s)
	}
	if rms < 0.01 {
		t.Errorf("%s: silent, RMS %.4f", what, rms)
	}
}

func writeWAV(t *testing.T, path string, samples []float32) {
	t.Helper()
	path, err := filepath.Abs(path)
	if err != nil {
		t.Fatal(err)
	}
	file, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := errors.Join(audio.WriteWAV16(file, samples, 48000), file.Close()); err != nil {
		t.Fatal(err)
	}
	t.Logf("wrote %s", path)
}

func TestLogitParityAndEarlySpeechSpeedGate(t *testing.T) {
	if raceEnabled() {
		t.Skip("too slow with the race detector")
	}
	// Who asks for the audio or the speed must not get an ok without them, as
	// go test hides a skipped test.
	if os.Getenv("VIENEU_TEST_WAV") != "" || os.Getenv("VIENEU_TEST_SPEED_GATE") != "" {
		switch {
		case realPath() == "":
			t.Fatal(needModel)
		case voicesDir() == "":
			t.Fatal(needVoices)
		}
	}
	pool := newPool(t, 0)
	s := newSpeech(t, pool, "xuan_vinh", sentence)
	m, ctx := s.m, context.Background()
	t.Logf("kernels %s, %s/%s, %d CPUs, %d threads", kernels.KernelBackend(), runtime.GOOS, runtime.GOARCH, runtime.NumCPU(), pool.Threads())

	var short referenceCase
	readJSON(t, "testdata/short_q8.json", &short)
	wantReference(t, m, "q8", []referenceCase{short})

	// Cancellation after three frames.
	want, err := stream(ctx, m, s.prompt, s.opts)
	if err != nil {
		t.Fatal(err)
	}
	cancelled, cancel := context.WithCancel(ctx)
	var at time.Time
	n := 0
	err = m.GenerateFramesStream(cancelled, s.prompt, s.opts, func([16]int32) error {
		if n++; n == 3 {
			cancel()
			at = time.Now()
		}
		return nil
	})
	if d := time.Since(at); err != context.Canceled || n != 3 || d > 100*time.Millisecond {
		t.Errorf("cancelled after 3 frames: %d frames, error %v, %v later", n, err, d)
	}
	got, err := stream(ctx, m, s.prompt, s.opts)
	if err != nil {
		t.Fatal(err)
	}
	wantFrames(t, "after a cancelled call", got, want)

	rows, err := m.promptRows(s.prompt, s.opts)
	if err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	if err := m.prefill(ctx, rows, maxBatch); err != nil {
		t.Fatal(err)
	}
	t.Logf("prefill of %d rows: %.0f ms", len(rows), 1e3*time.Since(start).Seconds())

	start = time.Now()
	samples := s.offline(t)
	offlineRTF := time.Since(start).Seconds() / seconds(len(samples))
	wantSpeech(t, "offline", samples)
	path := os.Getenv("VIENEU_TEST_WAV")
	if path == "" {
		path = filepath.Join(t.TempDir(), "speech.wav")
	}
	writeWAV(t, path, samples)

	samples, times := s.streamed(t)
	wantSpeech(t, "stream", samples)
	streamRTF := times.total.Seconds() / seconds(len(samples))
	t.Logf("offline RTF %.3f; stream TTFA %.0f ms, RTF %.3f, longest wait for audio %.0f ms",
		offlineRTF, 1e3*times.first.Seconds(), streamRTF, 1e3*times.gap.Seconds())
	if os.Getenv("VIENEU_TEST_SPEED_GATE") == "1" {
		if offlineRTF > 0.5 || times.first > 500*time.Millisecond || streamRTF > 0.7 || times.gap > 0 {
			t.Error("too slow: the limits are an RTF of 0.50 offline, and 500 ms and 0.70 for a stream without waits")
		}
	} else {
		t.Log("set VIENEU_TEST_SPEED_GATE=1 to check the speed too")
	}
}

// maxText is where the official package cuts a normalized text, in characters.
const maxText = 256

// TestSay speaks VIENEU_TEST_TEXT, so that one can hear the model before there is a
// program for it:
//
//	VIENEU_TEST_TEXT='Chào bạn. [cười]' CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd \
//		go test ./internal/v3turbo -run TestSay -v -count=1
//
// Without GOAMD64 and GOEXPERIMENT it speaks too, but slower, with the scalar kernels. On
// ARM64 leave out GOAMD64.
//
// The voice is VIENEU_TEST_VOICE, or else xuan_vinh, and the audio goes to
// VIENEU_TEST_WAV, or else to vieneu.wav in the directory for temporary files. If the
// text has several lines, each one gets a file: vieneu-1.wav, vieneu-2.wav.
func TestSay(t *testing.T) {
	text := os.Getenv("VIENEU_TEST_TEXT")
	if text == "" {
		t.Skip("nothing to say: set VIENEU_TEST_TEXT")
	}
	var lines []string
	for line := range strings.Lines(text) {
		if line = strings.TrimSpace(line); line != "" {
			lines = append(lines, line)
		}
	}
	dictionary := os.Getenv("VIENEU_TEST_G2P_DICT")
	if dictionary == "" {
		dictionary = firstExisting(filepath.Join("..", "..", ".scratch", "vieneu-app", "engine", "sea_g2p.bin"),
			filepath.Join(assets.DefaultHome(), "sea_g2p.bin"))
	}
	voice := cmp.Or(os.Getenv("VIENEU_TEST_VOICE"), "xuan_vinh")
	switch {
	case len(lines) == 0:
		t.Fatal("VIENEU_TEST_TEXT has only spaces")
	case realPath() == "":
		t.Fatal(needModel)
	case voicesDir() == "":
		t.Fatal(needVoices)
	case dictionary == "":
		t.Fatal(needDict)
	case firstExisting(filepath.Join(voicesDir(), voice)) == "":
		t.Fatalf("no voice %q in %s; the preset ones are %s", voice, voicesDir(), strings.Join(assets.PresetVoiceIDs(), ", "))
	}
	pipeline, err := g2p.NewPipeline(dictionary)
	if err != nil {
		t.Fatal(err)
	}
	defer pipeline.Close()
	path := cmp.Or(os.Getenv("VIENEU_TEST_WAV"), filepath.Join(os.TempDir(), "vieneu.wav"))

	const tooLong = "the text is too long for one pass of the model, and cutting it into parts comes later; use shorter lines"
	phonemes := make([]string, len(lines))
	for i, line := range lines { // all of them before the model, which takes its time
		normalized := pipeline.Normalize(line)
		phonemes[i] = pipeline.Phonemize(line)
		t.Logf("text:       %s", line)
		t.Logf("normalized: %s", normalized)
		t.Logf("phonemes:   %s", phonemes[i])
		if n := utf8.RuneCountInString(normalized); n > maxText {
			t.Errorf("%s: %d characters after normalizing, of at most %d", tooLong, n, maxText)
		}
		if strings.Trim(phonemes[i], " .,!?") == "" {
			t.Error("there is nothing to say in this text")
		}
	}
	if t.Failed() {
		return
	}

	t.Logf("kernels: %s", kernels.KernelBackend())
	s := newSpeech(t, newPool(t, 0), voice, phonemes[0])
	for i := range lines {
		s.prompt = realPrompt(t, s.m, voice, phonemes[i])
		start := time.Now()
		samples := s.offline(t)
		took := time.Since(start)
		if frames := len(samples) / s.codec.DownsampleRate(); frames >= s.opts.MaxFrames {
			t.Fatalf("%s: the speech is cut off after %.0f s", tooLong, seconds(len(samples)))
		}
		t.Logf("voice %s: %.2f s of speech in %.2f s, RTF %.3f", voice, seconds(len(samples)), took.Seconds(), took.Seconds()/seconds(len(samples)))
		file := path
		if len(lines) > 1 {
			ext := filepath.Ext(path)
			file = fmt.Sprintf("%s-%d%s", strings.TrimSuffix(path, ext), i+1, ext)
		}
		writeWAV(t, file, samples)
	}
}

func benchThreads(b *testing.B, run func(b *testing.B, pool *kernels.Pool)) {
	for _, threads := range []int{1, 4, 0} {
		pool := newPool(b, threads)
		name := fmt.Sprintf("threads=%d", threads)
		if threads == 0 {
			name = fmt.Sprintf("default=%d", pool.Threads())
		}
		b.Run(name, func(b *testing.B) {
			b.ReportAllocs()
			run(b, pool)
		})
	}
}

func benchPrefill(b *testing.B, size int) {
	benchThreads(b, func(b *testing.B, pool *kernels.Pool) {
		m := load(b, openReal(b), pool)
		p := realPrompt(b, m, "xuan_vinh", strings.Repeat(sentence, 3))
		p.TextTokens = p.TextTokens[:size-3-len(p.RefCodes)]
		rows, err := m.promptRows(p, GenerateOptions{})
		if err != nil || len(rows) != size {
			b.Fatal(len(rows), err)
		}
		for b.Loop() {
			if err := m.prefill(context.Background(), rows, maxBatch); err != nil {
				b.Fatal(err)
			}
		}
	})
}

func BenchmarkPrefill100(b *testing.B) { benchPrefill(b, 100) }
func BenchmarkPrefill200(b *testing.B) { benchPrefill(b, 200) }

// BenchmarkFrame computes 100 frames at a time, with 103 to 202 positions in the
// cache.
func BenchmarkFrame(b *testing.B) {
	benchThreads(b, func(b *testing.B, pool *kernels.Pool) {
		m := load(b, openReal(b), pool)
		s, err := m.start(context.Background(), realPrompt(b, m, "xuan_vinh", sentence), DefaultGenerateOptions())
		if err != nil {
			b.Fatal(err)
		}
		defer m.release()
		s.maxFrames = 100
		for b.Loop() {
			if _, _, err := m.take(context.Background(), s, 0, 100, nil); err != nil {
				b.Fatal(err)
			}
		}
		b.ReportMetric(float64(b.Elapsed().Milliseconds())/float64(100*b.N), "ms/frame")
	})
}

func BenchmarkPipelineOffline(b *testing.B) {
	benchThreads(b, func(b *testing.B, pool *kernels.Pool) {
		s := newSpeech(b, pool, "xuan_vinh", sentence)
		total := 0.0
		for b.Loop() {
			total += seconds(len(s.offline(b)))
		}
		b.ReportMetric(b.Elapsed().Seconds()/total, "RTF")
	})
}

func BenchmarkPipelineStream(b *testing.B) {
	benchThreads(b, func(b *testing.B, pool *kernels.Pool) {
		s := newSpeech(b, pool, "xuan_vinh", sentence)
		total, first := 0.0, time.Duration(0)
		for b.Loop() {
			audio, times := s.streamed(b)
			total += seconds(len(audio))
			first += times.first
		}
		b.ReportMetric(b.Elapsed().Seconds()/total, "RTF")
		b.ReportMetric(1e3*first.Seconds()/float64(b.N), "TTFA-ms")
	})
}
