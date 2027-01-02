package vieneu

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/duongbui234/vieneu-tts-go/internal/speaker"
)

const (
	short = "Xin chào."
	// Two paragraphs with more than a chunk.
	long = "Hôm nay trời đẹp, chúng tôi đi chơi ở công viên với các bạn học sinh. Có người hỏi: đi đâu? " +
		"Một, hai, ba, bốn, năm, sáu, bảy, tám, chín, mười, mười một, mười hai, mười ba, mười bốn, mười lăm, mười sáu, " +
		"mười bảy, mười tám, mười chín, hai mươi, hai mươi mốt, hai mươi hai, hai mươi ba, hai mươi bốn.\n" +
		"Sau đó tất cả mọi người đều về nhà."
)

// speak returns the speech for a request, which must succeed.
func speak(t testing.TB, e *Engine, req Request) []float32 {
	t.Helper()
	a, err := e.Synthesize(t.Context(), req)
	if err != nil {
		t.Fatal(err)
	}
	if a.SampleRate != 48000 || len(a.Samples) == 0 {
		t.Fatalf("%d samples at %d Hz", len(a.Samples), a.SampleRate)
	}
	return a.Samples
}

// collect returns the speech of a stream and checks its chunks.
func collect(t testing.TB, e *Engine, req Request) []float32 {
	t.Helper()
	var all []float32
	index, final := 0, false
	err := e.SynthesizeStream(t.Context(), req, func(c Chunk) error {
		if c.Index != index || c.SampleRate != 48000 || final || len(c.Samples) == 0 && !c.Final {
			t.Errorf("chunk %d has index %d, rate %d, %d samples, final %v after %v", index, c.Index, c.SampleRate, len(c.Samples), c.Final, final)
		}
		index++
		final = c.Final
		all = append(all, c.Samples...)
		for i := range c.Samples { // which it may
			c.Samples[i] = 9
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if !final {
		t.Error("the last chunk is not final")
	}
	return all
}

// difference returns the largest one between two samples.
func difference(a, b []float32) float64 {
	if len(a) != len(b) {
		return math.Inf(1)
	}
	worst := 0.0
	for i := range a {
		worst = max(worst, math.Abs(float64(a[i]-b[i])))
	}
	return worst
}

// rounding is what the division of a stream can change, which depends on the time that
// everything takes.
const rounding = 1e-4

// logger returns a logger that writes into the buffer.
func logger() (*slog.Logger, *bytes.Buffer) {
	var b bytes.Buffer
	return slog.New(slog.NewTextHandler(&b, nil)), &b
}

func TestSIMDGuardrailOptions(t *testing.T) {
	// For all builds and processors.
	for _, c := range []struct {
		arch string
		want []string
	}{
		{"amd64", []string{"GOAMD64=v3 GOEXPERIMENT=simd"}},
		{"arm64", []string{"with GOEXPERIMENT=simd"}},
		{"riscv64", []string{"riscv64"}},
	} {
		log, out := logger()
		err := checkSIMD(false, c.arch, Options{RequireSIMD: true}, log)
		if !errors.Is(err, ErrSIMDRequired) || out.Len() > 0 {
			t.Errorf("%s: RequireSIMD: error %v, log %q", c.arch, err, out)
		}
		if err := checkSIMD(false, c.arch, Options{}, log); err != nil {
			t.Errorf("%s: %v", c.arch, err)
		}
		for _, want := range c.want {
			if !strings.Contains(err.Error(), want) || !strings.Contains(out.String(), want) || !strings.Contains(out.String(), "WARN") {
				t.Errorf("%s: no %q in the error %q or the warning %q", c.arch, want, err, out)
			}
		}
		out.Reset()
		if err := checkSIMD(false, c.arch, Options{AllowScalar: true}, log); err != nil || out.Len() > 0 {
			t.Errorf("%s: AllowScalar: error %v, log %q", c.arch, err, out)
		}
		if err := checkSIMD(true, c.arch, Options{RequireSIMD: true}, log); err != nil || out.Len() > 0 {
			t.Errorf("%s: with SIMD: error %v, log %q", c.arch, err, out)
		}
	}

	// For this build.
	log, out := logger()
	opts := tinyOptions(t, tinyModel())
	opts.Logger, opts.AllowScalar = log, false
	open(t, opts)
	if warned := strings.Contains(out.String(), "SIMD"); warned == SIMDEnabled() {
		t.Errorf("kernels %s, log %q", KernelBackend(), out)
	}
	opts.RequireSIMD = true
	e, err := Open(t.Context(), opts)
	if SIMDEnabled() {
		if err != nil {
			t.Fatal(err)
		}
		e.Close()
	} else if !errors.Is(err, ErrSIMDRequired) {
		t.Errorf("RequireSIMD: %v", err)
	}
}

func TestOpenErrors(t *testing.T) {
	_, err := Open(t.Context(), Options{Home: t.TempDir(), AllowScalar: true})
	if !errors.Is(err, ErrAssetMissing) {
		t.Errorf("an empty directory: %v", err)
	}
	for _, want := range []string{"vieneu-v3-turbo-q8_0.gguf", "vieneu.Download", "vieneu download"} {
		if err != nil && !strings.Contains(err.Error(), want) {
			t.Errorf("no %q in %q", want, err)
		}
	}
	if errors.Is(errors.New("something else"), ErrAssetMissing) {
		t.Error("any error is ErrAssetMissing")
	}

	goroutines := runtime.NumGoroutine()
	opts := tinyOptions(t, []byte("GGUF, but not really"))
	if _, err := Open(t.Context(), opts); err == nil || errors.Is(err, ErrAssetMissing) || !strings.Contains(err.Error(), "gguf") {
		t.Errorf("a damaged model: %v", err)
	}
	opts = tinyOptions(t, tinyModel())
	opts.DictPath = opts.ModelPath
	if _, err := Open(t.Context(), opts); err == nil || !strings.Contains(err.Error(), "dictionary") {
		t.Errorf("a damaged dictionary: %v", err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := Open(ctx, tinyOptions(t, tinyModel())); err != context.Canceled {
		t.Errorf("a cancelled Open: %v", err)
	}
	for range 100 {
		if runtime.NumGoroutine() <= goroutines {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Errorf("%d goroutines, %d before", runtime.NumGoroutine(), goroutines)
}

// TestOwnDictionary speaks without sea_g2p.bin.
func TestOwnDictionary(t *testing.T) {
	opts := tinyOptions(t, tinyModel())
	opts.DictPath = ""
	e := open(t, opts)
	if got, want := e.text.Phonemize("nghe podcast"), "ŋˈɛ pˈɑːdkæst."; got != want {
		t.Errorf("%q, want %q", got, want)
	}
	if _, err := e.Synthesize(t.Context(), Request{Text: short, Voice: "doan_trang"}); err != nil {
		t.Error(err)
	}
}

// TestOpenRefusesOtherModels has files whose parts are fine by themselves, but would
// fail or make noise with a voice or with each other.
func TestOpenRefusesOtherModels(t *testing.T) {
	for want, change := range map[string]func(*tinySizes){
		"2048 audio codes":     func(s *tinySizes) { s.audioVocab = 2048 },
		"512 audio codes":      func(s *tinySizes) { s.audioVocab = 512 },
		"codebooks of 512":     func(s *tinySizes) { s.codebook = 512 },
		"voices of 256 values": func(s *tinySizes) { s.embedding = 256 },
		"1920 samples":         func(s *tinySizes) { s.frame = 1920 },
		"voice of 125 frames":  func(s *tinySizes) { s.positions = 129 },
	} {
		sizes := realSizes
		change(&sizes)
		opts := tinyOptions(t, tinyGGUF(sizes))
		e, err := Open(t.Context(), opts)
		if err == nil {
			e.Close()
		}
		if err == nil || !strings.Contains(err.Error(), want) || !strings.Contains(err.Error(), opts.ModelPath) {
			t.Errorf("error %v, want one about %s", err, want)
		}
	}
	// The fewest positions that are enough.
	sizes := realSizes
	sizes.positions = 130
	open(t, tinyOptions(t, tinyGGUF(sizes)))
}

func TestRequestErrors(t *testing.T) {
	e := openTiny(t)
	nan, inf := math.NaN(), float32(math.Inf(1))
	broken := tinyVoice("x")
	broken.RefCodes[3][5] = codebookSize
	huge := tinyVoice("x")
	huge.SpeakerEmb[7] = 3e38
	voice := tinyVoice("x")
	for name, c := range map[string]struct {
		req  Request
		want string
	}{
		"no text":              {Request{}, "nothing to say"},
		"only marks":           {Request{Text: " … \n***\n"}, "nothing to say"},
		"slow":                 {Request{Text: short, Speed: 0.49}, "Speed"},
		"fast":                 {Request{Text: short, Speed: 2.1}, "Speed"},
		"negative speed":       {Request{Text: short, Speed: -1}, "Speed"},
		"NaN speed":            {Request{Text: short, Speed: nan}, "Speed"},
		"NaN temperature":      {Request{Text: short, Temperature: float32(nan)}, "Temperature"},
		"infinite temperature": {Request{Text: short, Temperature: -inf}, "Temperature"},
		"TopP of 1.1":          {Request{Text: short, TopP: 1.1}, "TopP"},
		"negative TopP":        {Request{Text: short, TopP: -0.1}, "TopP"},
		"NaN TopP":             {Request{Text: short, TopP: float32(nan)}, "TopP"},
		"negative TopK":        {Request{Text: short, TopK: -1}, "TopK"},
		"two voices":           {Request{Text: short, Voice: "xuan_vinh", CustomVoice: voice}, "only one"},
		"two clips":            {Request{Text: short, CustomVoice: voice, RefAudioWAV: []byte{}}, "only one"},
		"empty clip":           {Request{Text: short, RefAudioWAV: []byte{}}, "WAV"},
		"broken voice":         {Request{Text: short, CustomVoice: broken}, "1024"},
		"huge voice":           {Request{Text: short, CustomVoice: huge}, "3e+38 in SpeakerEmb at index 7"},
		"empty voice":          {Request{Text: short, CustomVoice: &Voice{}}, "0 frames"},
		"unknown voice":        {Request{Text: short, Voice: "nobody"}, `unknown voice "nobody"`},
		"path as voice":        {Request{Text: short, Voice: "../voices/xuan_vinh"}, "unknown voice"},
	} {
		a, err := e.Synthesize(t.Context(), c.req)
		if err == nil || a != nil || !strings.Contains(err.Error(), c.want) || !strings.HasPrefix(err.Error(), "vieneu: ") {
			t.Errorf("%s: error %v, want one about %q", name, err, c.want)
		}
		streamErr := e.SynthesizeStream(t.Context(), c.req, func(Chunk) error {
			t.Errorf("%s: audio", name)
			return nil
		})
		if streamErr == nil || err == nil || streamErr.Error() != err.Error() {
			t.Errorf("%s: a stream has the error %v", name, streamErr)
		}
		unknown := strings.Contains(c.want, "unknown voice")
		if errors.Is(err, ErrUnknownVoice) != unknown || errors.Is(err, ErrInvalidInput) == unknown {
			t.Errorf("%s: %v is ErrUnknownVoice: %v, ErrInvalidInput: %v", name, err, errors.Is(err, ErrUnknownVoice), errors.Is(err, ErrInvalidInput))
		}
	}
}

func TestSettings(t *testing.T) {
	opts, speed, err := (&Request{}).settings()
	if err != nil || speed != 1 || opts.Temperature != 0.8 || opts.TopP != 0.95 || opts.TopK != 25 || opts.Seed == 0 {
		t.Errorf("defaults: %+v, speed %v, error %v", opts, speed, err)
	}
	if again, _, _ := (&Request{}).settings(); again.Seed == opts.Seed {
		t.Error("the same random seed twice")
	}
	opts, speed, err = (&Request{Speed: 2, Seed: 7, Temperature: -1, TopP: 1, TopK: 3}).settings()
	if err != nil || speed != 2 || opts.Temperature != -1 || opts.TopP != 1 || opts.TopK != 3 || opts.Seed != 7 {
		t.Errorf("own values: %+v, speed %v, error %v", opts, speed, err)
	}
}

func TestSynthesize(t *testing.T) {
	e := openTiny(t)
	a := speak(t, e, Request{Text: short, Seed: 1})
	if !slices.Equal(speak(t, e, Request{Text: short, Seed: 1, Voice: "xuan_vinh"}), a) {
		t.Error("the same seed and voice give other audio")
	}
	for name, req := range map[string]Request{
		"another seed":  {Text: short, Seed: 2},
		"a random seed": {Text: short},
		"another voice": {Text: short, Seed: 1, Voice: "doan_trang"},
		"temperature":   {Text: short, Seed: 1, Temperature: 0.5},
		"TopP":          {Text: short, Seed: 1, TopP: 0.5},
		"TopK":          {Text: short, Seed: 1, TopK: 2},
	} {
		if slices.Equal(speak(t, e, req), a) {
			t.Errorf("%s makes no difference", name)
		}
	}
	// Greedy speech does not depend on the seed.
	if !slices.Equal(speak(t, e, Request{Text: short, Temperature: -1}), speak(t, e, Request{Text: short, Temperature: -1})) {
		t.Error("greedy speech differs")
	}
	// A CustomVoice is as good as its name.
	if !slices.Equal(speak(t, e, Request{Text: short, Seed: 1, CustomVoice: tinyVoice("xuan_vinh")}), a) {
		t.Error("the voice xuan_vinh as CustomVoice gives other audio")
	}

	// Only in this direction, as noise has no periods that could be repeated.
	fast := speak(t, e, Request{Text: short, Seed: 1, Speed: 2})
	if r := float64(len(fast)) / float64(len(a)); r < 0.4 || r > 0.6 {
		t.Errorf("speed 2: %.2f times as long", r)
	}
}

func TestPassageSeeds(t *testing.T) {
	seen := map[uint64]bool{}
	for seed := range uint64(10) {
		for i := range 10 {
			seen[passageSeed(seed, i)] = true
		}
	}
	if len(seen) != 100 || passageSeed(1, 2) != passageSeed(1, 2) {
		t.Errorf("%d seeds for 100 passages", len(seen))
	}
}

func TestVoiceIsCopied(t *testing.T) {
	e := openTiny(t)
	// The second passage begins after the first chunk.
	req := Request{Text: "Hôm nay trời đẹp, đi chơi.\nChúng tôi đi chơi nhé.", Seed: 1, CustomVoice: tinyVoice("x")}
	want := collect(t, e, req)
	var got []float32
	err := e.SynthesizeStream(t.Context(), req, func(c Chunk) error {
		clear(req.CustomVoice.RefCodes)
		clear(req.CustomVoice.SpeakerEmb)
		got = append(got, c.Samples...)
		return nil
	})
	if err != nil || difference(got, want) > rounding {
		t.Errorf("changing the voice during a call changed the speech: error %v", err)
	}
}

// TestStreamEqualsWhole compares greedy speech, for which neither way ignores what the
// model says about the end.
func TestStreamEqualsWhole(t *testing.T) {
	e := openTiny(t)
	for _, speed := range []float64{1, 1.3} {
		req := Request{Text: long, Temperature: -1, Speed: speed}
		if raceEnabled() {
			req.Text = "Hôm nay trời đẹp, đi chơi.\nChúng tôi đi chơi nhé."
		}
		whole, stream := speak(t, e, req), collect(t, e, req)
		if len(whole) != len(stream) {
			t.Fatalf("speed %v: %d samples in a stream, %d as a whole", speed, len(stream), len(whole))
		}
		worst := difference(whole, stream)
		t.Logf("speed %v: %.1f s, largest difference %.2g", speed, float64(len(whole))/sampleRate, worst)
		if speed == 1 && worst > rounding { // the speed change can find other periods after a rounding
			t.Errorf("speed %v: a difference of %v", speed, worst)
		}
	}
}

func TestPassages(t *testing.T) {
	// With so few positions, a full chunk does not fit.
	log, out := logger()
	sizes := realSizes
	sizes.positions = 420
	opts := tinyOptions(t, tinyGGUF(sizes))
	opts.Logger = log
	e := open(t, opts)
	word := strings.Repeat("mười ", 60) + "."
	ps, err := e.prepare(t.Context(), word+"\n***\n"+short+" "+strings.Repeat("ơ", 1000))
	if err != nil {
		t.Fatal(err)
	}
	for i, p := range ps {
		if room := e.model.Room(len(p.tokens), maxRefFrames); room < p.likelyFrames() {
			t.Errorf("passage %d has %d phonemes and room for %d frames", i, p.phonemes, room)
		}
	}
	if len(ps) < 6 {
		t.Errorf("%d passages", len(ps))
	}
	marks := 0
	for _, p := range ps {
		if p.before == atPauseMark {
			marks++
		}
	}
	if marks != 1 {
		t.Errorf("%d long pauses", marks)
	}

	p := passage{phonemes: 100}
	if got := p.maxFrames(900); got != 300 {
		t.Errorf("at most %d frames for a short passage, want 300", got)
	}
	p.phonemes = 400
	if got := p.maxFrames(900); got != 600 {
		t.Errorf("at most %d frames for a long passage, want 600", got)
	}
	if got := p.maxFrames(500); got != 500 {
		t.Errorf("at most %d frames with room for 500", got)
	}
	if raceEnabled() {
		return
	}

	// The tiny model goes on until it is stopped.
	if speak(t, e, Request{Text: short}); out.Len() > 0 {
		t.Errorf("log %q after a short text", out)
	}
	speak(t, e, Request{Text: long, Seed: 1})
	if s := out.String(); !strings.Contains(s, "WARN") || !strings.Contains(s, "passage=") || strings.Contains(s, "mười") {
		t.Errorf("log %q, want a warning without the text", s)
	}
}

// TestPrepareLongEnglish has English parts that are too long for the model, which once
// were cut without end.
func TestPrepareLongEnglish(t *testing.T) {
	e := openTiny(t)
	ctx, cancel := context.WithTimeout(t.Context(), 20*time.Second)
	defer cancel()
	for _, text := range []string{
		"<en>" + strings.Repeat("XQZ ", 50) + "</en>",
		"<en>" + strings.Repeat("we can do it ", 32) + "</en>",
		"<en>" + strings.Repeat("XQZ", 300) + "</en>",
		"Xin <en><en>" + strings.Repeat("XQZ ", 100) + "</en></en> chào.",
	} {
		ps, err := e.prepare(ctx, text)
		if err != nil || len(ps) < 2 {
			t.Errorf("%.20q: %d passages, error %v", text, len(ps), err)
		}
		for i, p := range ps {
			if room := e.model.Room(len(p.tokens), maxRefFrames); room < p.likelyFrames() {
				t.Errorf("%.20q: passage %d has %d phonemes and room for %d frames", text, i, p.phonemes, room)
			}
		}
	}
}

// FuzzPrepare looks for texts that make the engine fail, or work without end, on the
// way to passages. A passage that does not fit the model would fail in the middle of
// the speech.
func FuzzPrepare(f *testing.F) {
	for _, text := range []string{
		long, "<en>" + strings.Repeat("XQZ ", 50) + "</en>", "<en>" + strings.Repeat("XQZ", 100) + "</en>",
		"<en>a <en>b</en> c</en> " + strings.Repeat("<en>", 60), "</en>" + strings.Repeat("XQZ ", 80) + "<en>",
		strings.Repeat("[cười]<|emotion_2|>", 40), "[" + strings.Repeat("xin ", 80) + "]",
		"<math>" + strings.Repeat("x^2+", 60) + "1</math>", strings.Repeat("ơ", 600), strings.Repeat("Xqz", 200),
		strings.Repeat("9", 400), "“" + strings.Repeat("một câu. ", 60), "***\n\n=====\r\n…",
	} {
		f.Add(text)
	}
	e := openTiny(f)
	f.Fuzz(func(t *testing.T, text string) {
		if len(text) > 3*maxSentence {
			return
		}
		ctx, cancel := context.WithTimeout(t.Context(), 20*time.Second)
		defer cancel()
		ps, err := e.prepare(ctx, text)
		if err != nil && !errors.Is(err, ErrInvalidInput) {
			t.Fatal(err)
		}
		for i, p := range ps {
			if room := e.model.Room(len(p.tokens), maxRefFrames); len(p.tokens) == 0 || room < 1 {
				t.Errorf("passage %d has %d tokens and room for %d frames", i, len(p.tokens), room)
			}
		}
	})
}

func TestWindowSize(t *testing.T) {
	for _, c := range []struct {
		lead float64
		want int
	}{{-3, 4}, {0, 4}, {0.19, 4}, {0.2, 6}, {0.55, 8}, {1.1, decodeWindow}, {60, decodeWindow}} {
		if got := windowSize(c.lead); got != c.want {
			t.Errorf("%v s ahead: %d frames, want %d", c.lead, got, c.want)
		}
	}
}

func TestCallbackErrorAndPanic(t *testing.T) {
	e := openTiny(t)
	want := speak(t, e, Request{Text: short, Seed: 1})
	mine := errors.New("mine")
	n := 0
	err := e.SynthesizeStream(t.Context(), Request{Text: short}, func(Chunk) error { n++; return mine })
	if err != mine || n != 1 {
		t.Errorf("error %v after %d chunks", err, n)
	}
	func() {
		defer func() {
			if recover() != "mine" {
				t.Error("the panic got lost")
			}
		}()
		e.SynthesizeStream(t.Context(), Request{Text: short}, func(Chunk) error { panic("mine") })
	}()
	if !slices.Equal(speak(t, e, Request{Text: short, Seed: 1}), want) {
		t.Error("the speech differs afterwards")
	}
}

func TestEngineConcurrencyCancellationAndVoiceSwitching(t *testing.T) {
	e := openTiny(t)
	testSharing(t, e, long, short)
}

// testSharing uses an engine from several goroutines with two voices, of which some
// calls are cancelled.
func testSharing(t *testing.T, e *Engine, long, short string) {
	request := func(voice string) Request { return Request{Text: short, Voice: voice, Seed: 1} }
	voices := []string{"xuan_vinh", "doan_trang"}
	want := map[string][]float32{}
	stream := map[string][]float32{}
	for _, v := range voices {
		want[v], stream[v] = speak(t, e, request(v)), collect(t, e, request(v))
	}
	if slices.Equal(want[voices[0]], want[voices[1]]) {
		t.Error("both voices sound the same")
	}

	limit := time.Second
	if raceEnabled() {
		limit *= 20
	}
	var wg sync.WaitGroup
	for i := range 2 {
		for _, v := range voices {
			wg.Go(func() {
				got, err := e.Synthesize(t.Context(), request(v))
				if err != nil || !slices.Equal(got.Samples, want[v]) {
					t.Errorf("%s, call %d: error %v, or the audio differs", v, i, err)
				}
			})
			wg.Go(func() {
				ctx, cancel := context.WithCancel(t.Context())
				var at time.Time
				err := e.SynthesizeStream(ctx, Request{Text: long, Voice: v}, func(c Chunk) error {
					if c.Index == 1 {
						cancel()
						at = time.Now()
					}
					return nil
				})
				if took := time.Since(at); !errors.Is(err, context.Canceled) || took > limit {
					t.Errorf("%s, cancelled stream %d: error %v after %v", v, i, err, took)
				}
				cancel()
			})
		}
	}
	wg.Wait()
	for _, v := range []string{voices[0], voices[1], voices[0]} {
		if !slices.Equal(speak(t, e, request(v)), want[v]) || difference(collect(t, e, request(v)), stream[v]) > rounding {
			t.Errorf("%s sounds different after other calls", v)
		}
	}
}

func TestWaitingCallsAreCancelled(t *testing.T) {
	e := openTiny(t)
	e.turn <- struct{}{} // as a long call has it
	ctx, cancel := context.WithTimeoutCause(t.Context(), 20*time.Millisecond, errors.New("some cause"))
	defer cancel()
	if _, err := e.Synthesize(ctx, Request{Text: short}); err != context.DeadlineExceeded {
		t.Errorf("Synthesize: %v", err)
	}
	if err := e.SynthesizeStream(ctx, Request{Text: short}, func(Chunk) error { return nil }); err != context.DeadlineExceeded {
		t.Errorf("SynthesizeStream: %v", err)
	}
	if _, err := e.CloneVoice(ctx, nil); err != context.DeadlineExceeded {
		t.Errorf("CloneVoice: %v", err)
	}
	<-e.turn
	speak(t, e, Request{Text: short})
}

// TestCancelWithinTakes cancels while the model computes, which a callback cannot do.
func TestCancelWithinTakes(t *testing.T) {
	e := openTiny(t)
	text := strings.Repeat(long+"\n", 200)
	for range 3 {
		ctx, cancel := context.WithCancel(t.Context())
		timer := time.AfterFunc(30*time.Millisecond, cancel)
		if _, err := e.Synthesize(ctx, Request{Text: text}); err != context.Canceled {
			t.Errorf("error %v", err)
		}
		timer.Stop()
		cancel()
	}
}

func TestClose(t *testing.T) {
	opts := tinyOptions(t, tinyModel())
	e, err := Open(t.Context(), opts)
	if err != nil {
		t.Fatal(err)
	}
	// One call runs, one waits for its turn, and one comes too late.
	running := make(chan struct{})
	var wg sync.WaitGroup
	wg.Go(func() {
		err := e.SynthesizeStream(t.Context(), Request{Text: long}, func(c Chunk) error {
			if c.Index == 0 {
				close(running)
				<-e.closing.Done()
			}
			return nil
		})
		if err != ErrClosed {
			t.Errorf("a running call: %v", err)
		}
	})
	<-running
	wg.Go(func() {
		if _, err := e.Synthesize(t.Context(), Request{Text: short}); err != ErrClosed {
			t.Errorf("a waiting call: %v", err)
		}
	})
	for range 2 {
		wg.Go(func() {
			if err := e.Close(); err != nil {
				t.Errorf("Close: %v", err)
			}
		})
	}
	wg.Wait()
	_, err1 := e.Synthesize(t.Context(), Request{Text: short})
	err2 := e.SynthesizeStream(t.Context(), Request{Text: short}, nil)
	_, err3 := e.CloneVoice(t.Context(), nil)
	err4 := e.SaveVoice("x", tinyVoice("x"))
	err5 := e.DeleteVoice("x")
	_, err6 := e.ListVoices()
	for i, err := range []error{err1, err2, err3, err4, err5, err6} {
		if err != ErrClosed {
			t.Errorf("method %d of a closed engine: %v", i+1, err)
		}
	}
	if err := e.Close(); err != nil {
		t.Errorf("another Close: %v", err)
	}
}

// fakeEncoder describes a voice by its loudest sample.
type fakeEncoder struct {
	calls   int
	samples []float32
	rate    int
	err     error // to return
}

func (f *fakeEncoder) Extract(samples []float32, rate int) ([]float32, error) {
	f.calls++
	if f.err != nil {
		return nil, f.err
	}
	f.samples, f.rate = samples, rate
	emb := make([]float32, embeddingSize)
	for i := range emb {
		emb[i] = slices.Max(samples) * (1 + float32(i)/3)
	}
	return emb, nil
}

// wavFile returns a stereo WAV file of 32-bit floats.
func wavFile(samples []float32, rate int) []byte {
	body := make([]byte, 0, 8*len(samples))
	for _, v := range samples {
		bits := math.Float32bits(v)
		body = le.AppendUint32(le.AppendUint32(body, bits), bits)
	}
	head := fmt.Appendf(nil, "RIFF%sWAVEfmt %s", le.AppendUint32(nil, uint32(36+len(body))), le.AppendUint32(nil, 16))
	head, _ = binary.Append(head, le, []uint16{3, 2})
	head, _ = binary.Append(head, le, []uint32{uint32(rate), uint32(8 * rate)})
	head, _ = binary.Append(head, le, []uint16{8, 32})
	return append(le.AppendUint32(append(head, "data"...), uint32(len(body))), body...)
}

func TestCloneVoice(t *testing.T) {
	log, out := logger()
	opts := tinyOptions(t, tinyModel())
	opts.Logger = log
	e := open(t, opts)

	// The file of the speaker encoder is not there, which the next call tries again.
	clip := wavFile(slices.Concat(hush(500*ms), tone(4*sampleRate), hush(500*ms)), sampleRate/2)
	if _, err := e.CloneVoice(t.Context(), clip); !errors.Is(err, ErrAssetMissing) || !strings.Contains(err.Error(), "speaker_encoder.onnx") {
		t.Fatalf("without a speaker encoder: %v", err)
	}
	encoder := &fakeEncoder{}
	loads := 0
	e.loadEncoder = func(context.Context) (voiceEncoder, error) { loads++; return encoder, nil }

	v, err := e.CloneVoice(t.Context(), clip)
	if err != nil {
		t.Fatal(err)
	}
	// 8 s of sound at 24 kHz, whose end is cut so that no more than that is left.
	if n := len(v.RefCodes); v.Name != "" || !v.Custom || n < 40 || n > 100 || len(v.SpeakerEmb) != embeddingSize {
		t.Errorf("voice %q, custom %v, %d frames, %d values", v.Name, v.Custom, n, len(v.SpeakerEmb))
	}
	if encoder.rate != sampleRate/2 || len(encoder.samples) != 5*sampleRate {
		t.Errorf("the encoder got %d samples at %d Hz", len(encoder.samples), encoder.rate)
	}
	if out.Len() > 0 {
		t.Errorf("log %q", out)
	}

	req := Request{Text: short, Seed: 1, CustomVoice: v}
	want := speak(t, e, req)
	if slices.Equal(want, speak(t, e, Request{Text: short, Seed: 1})) {
		t.Error("the cloned voice sounds like a preset one")
	}
	if !slices.Equal(speak(t, e, Request{Text: short, Seed: 1, RefAudioWAV: clip}), want) {
		t.Error("RefAudioWAV gives other audio than CloneVoice")
	}
	if err := e.SaveVoice("me", v); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(speak(t, e, Request{Text: short, Seed: 1, Voice: "me"}), want) {
		t.Error("the saved voice gives other audio")
	}

	// A short clip works, with a warning.
	if _, err := e.CloneVoice(t.Context(), wavFile(tone(sampleRate), sampleRate)); err != nil {
		t.Fatal(err)
	}
	if s := out.String(); !strings.Contains(s, "WARN") || !strings.Contains(s, "seconds=1") {
		t.Errorf("log %q, want a warning about 1 s", s)
	}
	if loads != 1 || encoder.calls != 3 {
		t.Errorf("the encoder was loaded %d times and called %d times", loads, encoder.calls)
	}
	if v, err := e.CloneVoice(t.Context(), []byte("RIFF")); !errors.Is(err, ErrInvalidInput) || v != nil || !strings.HasPrefix(err.Error(), "vieneu: ") {
		t.Errorf("no WAV file: %v, error %v", v, err)
	}
	encoder.err = fmt.Errorf("speaker: %w: 10 ms", speaker.ErrTooLittleSound)
	if v, err := e.CloneVoice(t.Context(), clip); !errors.Is(err, ErrInvalidInput) || v != nil || !strings.Contains(err.Error(), "10 ms") {
		t.Errorf("a clip without speech: %v, error %v", v, err)
	}
}

// TestLoadingIsShared has two calls that need the encoder while a third one cannot
// wait for it.
func TestLoadingIsShared(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		loads := 0
		e := &Engine{loading: make(chan struct{}, 1)}
		e.loadEncoder = func(context.Context) (voiceEncoder, error) {
			loads++
			time.Sleep(time.Second)
			if loads == 1 {
				return nil, os.ErrPermission
			}
			return &fakeEncoder{}, nil
		}
		ctx, cancel := context.WithTimeout(t.Context(), 500*time.Millisecond)
		defer cancel()
		results := make([]error, 4)
		var wg sync.WaitGroup
		for i := range results {
			wg.Go(func() {
				c := t.Context()
				if i == 1 {
					c = ctx
				}
				_, results[i] = e.voiceEncoder(c)
			})
			synctest.Wait()
		}
		wg.Wait()
		if want := []error{os.ErrPermission, context.DeadlineExceeded, nil, nil}; !slices.Equal(results, want) || loads != 2 {
			t.Errorf("%d loads, errors %v, want %v", loads, results, want)
		}
	})
}

func TestAudio(t *testing.T) {
	a := &Audio{Samples: []float32{0, 1, -1, 0.5}, SampleRate: 48000}
	if got := a.PCM16LE(); !bytes.Equal(got, []byte{0, 0, 0xff, 0x7f, 0x01, 0x80, 0, 0x40}) {
		t.Errorf("PCM % x", got)
	}
	var b bytes.Buffer
	if err := a.WriteWAV(&b); err != nil || !bytes.HasPrefix(b.Bytes(), []byte("RIFF")) || !bytes.HasSuffix(b.Bytes(), a.PCM16LE()) {
		t.Errorf("WAV % x, error %v", b.Bytes(), err)
	}
	a.Samples = make([]float32, 72_000)
	if d := a.Duration(); d != 1500*time.Millisecond {
		t.Errorf("it lasts %v", d)
	}
	if d := (&Audio{}).Duration(); d != 0 {
		t.Errorf("nothing lasts %v", d)
	}
}

func TestDownloadChecksItsOptions(t *testing.T) {
	err := Download(t.Context(), DownloadOptions{Home: filepath.Join(t.TempDir(), "x"), ModelVariant: "q4"})
	if err == nil || !strings.Contains(err.Error(), `"q4"`) {
		t.Errorf("error %v", err)
	}
}

// TestAutoDownloadIsLogged uses a context that is done, so that nothing is downloaded.
func TestAutoDownloadIsLogged(t *testing.T) {
	log, out := logger()
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := Open(ctx, Options{Home: t.TempDir(), AutoDownload: true, AllowScalar: true, Logger: log}); !errors.Is(err, context.Canceled) {
		t.Fatalf("error %v", err)
	}
	if s := out.String(); strings.Count(s, "\n") != 1 || !strings.Contains(s, "level=INFO") || !strings.Contains(s, "file=vieneu-v3-turbo-q8_0.gguf") {
		t.Errorf("log %q, want a line about the model", s)
	}
}

// TestHomeIsSettled changes the directory and the environment after Open.
func TestHomeIsSettled(t *testing.T) {
	opts := tinyOptions(t, tinyModel())
	dir := opts.Home
	dict, err := filepath.Abs(opts.DictPath)
	if err != nil {
		t.Fatal(err)
	}
	t.Chdir(dir)
	t.Setenv("VIENEU_HOME", "home")
	if err := os.WriteFile("encoder.onnx", []byte("no ONNX"), 0o600); err != nil {
		t.Fatal(err)
	}
	opts.Home, opts.DictPath, opts.ModelPath, opts.VoicesDir = "", dict, "model.gguf", "voices"
	byDefault := open(t, opts)
	opts.SpeakerEncoderPath = "encoder.onnx"
	withEncoder := open(t, opts)
	t.Chdir(t.TempDir())
	t.Setenv("VIENEU_HOME", "other")

	clip := wavFile(tone(sampleRate), sampleRate)
	want := filepath.Join(dir, "home", "speaker_encoder.onnx")
	if _, err := byDefault.CloneVoice(t.Context(), clip); !errors.Is(err, ErrAssetMissing) || !strings.Contains(err.Error(), want) {
		t.Errorf("error %v, want one about %s", err, want)
	}
	if _, err := withEncoder.CloneVoice(t.Context(), clip); err == nil || errors.Is(err, ErrAssetMissing) {
		t.Errorf("with an encoder that is no ONNX file: error %v", err)
	}
	if err := byDefault.SaveVoice("x", tinyVoice("x")); err != nil {
		t.Error(err)
	}
	if _, err := os.Stat(filepath.Join(dir, "home", "custom-voices", "x")); err != nil {
		t.Error(err)
	}
	if voices, err := withEncoder.ListVoices(); err != nil || len(voices) != 3 {
		t.Errorf("voices %v, error %v", voices, err)
	}
}

// TestOwnErrorsAreNotInvalidInput has what goes wrong without a mistake of the caller.
func TestOwnErrorsAreNotInvalidInput(t *testing.T) {
	e := openTiny(t)
	clip := wavFile(tone(sampleRate), sampleRate)
	_, missing := e.CloneVoice(t.Context(), clip)
	e.loadEncoder = func(context.Context) (voiceEncoder, error) {
		return &fakeEncoder{err: errors.New("the embedding has the value NaN")}, nil
	}
	_, broken := e.CloneVoice(t.Context(), clip)
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	_, cancelled := e.CloneVoice(ctx, nil)
	if err := os.Remove(filepath.Join(e.voices.presets, "doan_trang", refCodesFile)); err != nil {
		t.Fatal(err)
	}
	_, damaged := e.Synthesize(t.Context(), Request{Text: short, Voice: "doan_trang"})
	e.Close()
	_, closed := e.CloneVoice(t.Context(), nil)
	for name, err := range map[string]error{
		"no encoder": missing, "a broken encoder": broken, "cancelled": cancelled, "a damaged stored voice": damaged, "closed": closed,
	} {
		if err == nil || errors.Is(err, ErrInvalidInput) {
			t.Errorf("%s: %v is ErrInvalidInput", name, err)
		}
	}
}
