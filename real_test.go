package vieneu

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"iter"
	"log/slog"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/duongbui234/vieneu-tts-go/internal/assets"
	"github.com/duongbui234/vieneu-tts-go/internal/audio"
)

// These tests need the real model. They find its files through these variables, or else
// in .scratch/vieneu-app/engine or in the cache, where vieneu.Download puts them:
//
//	VIENEU_TEST_GGUF          the model
//	VIENEU_TEST_VOICES        the directory with the preset voices
//	VIENEU_TEST_SPEAKER_ONNX  speaker_encoder.onnx, for cloning only
//
// VIENEU_TEST_G2P_DICT may name a sea_g2p.bin to use instead of the built-in dictionary.
//
// With VIENEU_TEST_OUT they write what they say into that directory. To see how fast
// the engine is with a long text, and to hear it, on x86-64:
//
//	VIENEU_TEST_OUT=/tmp CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd \
//		go test . -run TestRealLongText -v -count=1
//
// VIENEU_TEST_TEXT replaces the text. Without the SIMD settings it is many times slower,
// and the tests are skipped then, unless VIENEU_TEST_OUT or VIENEU_TEST_TARGETS=1 asks for
// them. e2e_test.go measures everything else, with a shorter text.

// outputDir is where the audio goes, or "".
func outputDir() string { return os.Getenv("VIENEU_TEST_OUT") }

// targetsCount reports whether a missed target is an error.
func targetsCount() bool { return os.Getenv("VIENEU_TEST_TARGETS") == "1" }

// realFile returns the path in the environment, or else the first one that exists. If
// there is none, it skips the test, or fails it if the caller wants to see results: go
// test says nothing of a skipped test.
func realFile(t testing.TB, variable, scratch, cached string, wanted bool) string {
	t.Helper()
	if path := os.Getenv(variable); path != "" {
		return path
	}
	for _, path := range []string{filepath.Join(".scratch", "vieneu-app", "engine", scratch), filepath.Join(assets.DefaultHome(), cached)} {
		if _, err := os.Stat(path); err == nil {
			return path
		}
	}
	message := fmt.Sprintf("the real model is needed, but there is no %s: set %s, or get the files with vieneu.Download", cached, variable)
	if wanted {
		t.Fatal(message)
	}
	t.Skip(message)
	return ""
}

// openReal opens an engine with the real model, and with what it needs to clone voices. If
// that is not there, or this build is slow, it skips the test. If the caller or the
// environment wants to see results, it fails the test instead, or takes its time without
// SIMD kernels.
func openReal(t testing.TB, cloning, wanted bool) *Engine {
	t.Helper()
	wanted = wanted || outputDir() != "" || targetsCount()
	opts := Options{
		Home:        t.TempDir(), // for saved voices
		ModelPath:   realFile(t, "VIENEU_TEST_GGUF", "q8.gguf", "vieneu-v3-turbo-q8_0.gguf", wanted),
		VoicesDir:   realFile(t, "VIENEU_TEST_VOICES", "voices", "voices", wanted),
		DictPath:    os.Getenv("VIENEU_TEST_G2P_DICT"),
		AllowScalar: true,
		Logger:      slog.New(slog.NewTextHandler(t.Output(), nil)),
	}
	if cloning {
		opts.SpeakerEncoderPath = realFile(t, "VIENEU_TEST_SPEAKER_ONNX", "speaker_encoder.onnx", "speaker_encoder.onnx", wanted)
	}
	switch {
	case raceEnabled() && wanted:
		t.Fatal("the real model is too slow with the race detector")
	case raceEnabled():
		t.Skip("the real model is too slow with the race detector")
	case !SIMDEnabled() && !wanted: // it only takes long
		t.Skip("the real model is slow without SIMD kernels: set VIENEU_TEST_OUT to run this test all the same")
	}
	start := time.Now()
	e := open(t, opts)
	t.Logf("RESULT open %.0f ms, kernels %s, %s/%s, %d CPUs, %d threads",
		1e3*time.Since(start).Seconds(), KernelBackend(), runtime.GOOS, runtime.GOARCH, runtime.NumCPU(), e.pool.Threads())
	return e
}

func writeOut(t *testing.T, name string, samples []float32) {
	t.Helper()
	if outputDir() == "" {
		return
	}
	path, err := filepath.Abs(filepath.Join(outputDir(), name))
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := errors.Join((&Audio{samples, sampleRate}).WriteWAV(f), f.Close()); err != nil {
		t.Fatal(err)
	}
	t.Logf("wrote %s", path)
}

func seconds(samples []float32) float64 { return float64(len(samples)) / sampleRate }

func TestRealEngine(t *testing.T) {
	e := openReal(t, false, false)
	const (
		short = "Xin chào các bạn, hôm nay trời đẹp quá."
		long  = "Buổi sáng, cả nhà dậy sớm để chuẩn bị cho chuyến đi. Mẹ nấu xôi, bố kiểm tra lại xe, còn hai anh em thì " +
			"tranh nhau xem ai được ngồi ghế trước. Đường ra biển dài hơn một trăm cây số, hai bên là những cánh đồng lúa đang chín vàng."
	)
	testSharing(t, e, long, short)

	// Greedy speech is the same both ways.
	req := Request{Text: short, Temperature: -1, Seed: 1}
	whole, stream := speak(t, e, req), collect(t, e, req)
	d := difference(whole, stream)
	t.Logf("RESULT greedy speech of %.2f s and %.2f s in a stream, largest difference %.2g", seconds(whole), seconds(stream), d)
	if d > 0.01 {
		t.Error("a stream differs from the whole")
	}
	for speed, want := range map[float64]float64{0.5: 2, 2: 0.5} {
		req.Speed = speed
		if r := seconds(speak(t, e, req)) / seconds(whole); math.Abs(r/want-1) > 0.15 {
			t.Errorf("speed %v makes it %.2f times as long", speed, r)
		}
	}

	for way, slowest := range afterCancel(t, e, long, 12) {
		t.Logf("RESULT %s returns at most %.0f ms after it is cancelled", way, 1e3*slowest.Seconds())
		// The aim is 100 ms, which a busy or small machine can miss.
		if SIMDEnabled() && slowest > 300*time.Millisecond {
			t.Errorf("%s: %v is too long", way, slowest)
		}
	}
}

// afterCancel yields how long Synthesize and SynthesizeStream take at most to return after
// they are cancelled. It tries that at many moments of the time for the text, to hit the
// prompt, the frames and the codec. A call that goes on to its end and returns no error
// counts too, as it may not have noticed.
func afterCancel(t *testing.T, e *Engine, text string, moments int) iter.Seq2[string, time.Duration] {
	return func(yield func(string, time.Duration) bool) {
		start := time.Now()
		speak(t, e, Request{Text: text, Seed: 1})
		total := time.Since(start)
		for _, way := range []string{"Synthesize", "SynthesizeStream"} {
			var slowest time.Duration
			during := 0 // calls that were cancelled after their start
			for i := range moments {
				ctx, cancel := context.WithCancel(t.Context())
				at := make(chan time.Time, 1)
				time.AfterFunc(total*time.Duration(i)/time.Duration(moments), func() {
					at <- time.Now()
					cancel()
				})
				var err error
				if way == "Synthesize" {
					_, err = e.Synthesize(ctx, Request{Text: text, Seed: 1})
				} else {
					err = e.SynthesizeStream(ctx, Request{Text: text, Seed: 1}, func(Chunk) error { return nil })
				}
				now := time.Now()
				if err != nil && err != context.Canceled {
					t.Errorf("%s: error %v", way, err)
				}
				select {
				case a := <-at:
					slowest = max(slowest, now.Sub(a))
					if i > 0 && a.Before(now) {
						during++
					}
				default: // it was done before
				}
				cancel()
			}
			if during == 0 {
				t.Errorf("%s: no call was cancelled between its start and its end", way)
			}
			if !yield(way, slowest) {
				return
			}
		}
	}
}

// embed describes the voice of some speech.
func embed(t *testing.T, e *Engine, speech []float32) []float32 {
	t.Helper()
	encoder, err := e.voiceEncoder(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	emb, err := encoder.Extract(speech, sampleRate)
	if err != nil {
		t.Fatal(err)
	}
	return emb
}

func cosine(a, b []float32) float64 {
	var aa, bb, ab float64
	for i := range a {
		x, y := float64(a[i]), float64(b[i])
		aa += float64(x * x)
		bb += float64(y * y)
		ab += float64(x * y)
	}
	return ab / math.Sqrt(aa*bb)
}

// TestRealClone clones the WAV files that VIENEU_TEST_REF_WAV lists, separated like the
// directories of PATH, and compares the voices.
func TestRealClone(t *testing.T) {
	paths := filepath.SplitList(os.Getenv("VIENEU_TEST_REF_WAV"))
	if len(paths) == 0 {
		t.Skip("nothing to clone: set VIENEU_TEST_REF_WAV to one or more WAV files")
	}
	e := openReal(t, true, true)
	req := Request{Seed: 1, Text: "Đây là giọng nói vừa được tạo ra từ một đoạn ghi âm ngắn, hy vọng bạn nghe thấy giống với người thật."}
	presets := map[string][]float32{}
	for _, name := range []string{"xuan_vinh", "doan_trang"} {
		req.Voice = name
		presets[name] = embed(t, e, speak(t, e, req))
	}
	req.Voice = ""
	for i, path := range paths {
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		start := time.Now()
		voice, err := e.CloneVoice(t.Context(), data)
		if err != nil {
			t.Fatalf("clip %d: %v", i+1, err)
		}
		took := time.Since(start)
		req.CustomVoice = voice
		speech := speak(t, e, req)
		clip := voice.SpeakerEmb
		t.Logf("RESULT clip %d: cloned in %.0f ms into %d frames; speech of %.2f s; cosine with the clip %.3f, while xuan_vinh has %.3f and doan_trang %.3f",
			i+1, 1e3*took.Seconds(), len(voice.RefCodes), seconds(speech),
			cosine(clip, embed(t, e, speech)), cosine(clip, presets["xuan_vinh"]), cosine(clip, presets["doan_trang"]))

		if err := e.SaveVoice("clone", voice); err != nil {
			t.Fatal(err)
		}
		saved := req
		saved.CustomVoice, saved.Voice = nil, "clone"
		if !slices.Equal(speak(t, e, saved), speech) {
			t.Errorf("clip %d: the saved voice gives other audio", i+1)
		}
		if outputDir() != "" {
			if err := os.WriteFile(filepath.Join(outputDir(), fmt.Sprintf("clone-%d-ref.wav", i+1)), data, 0o644); err != nil {
				t.Fatal(err)
			}
		}
		writeOut(t, fmt.Sprintf("clone-%d-speech.wav", i+1), speech)
	}
}

// longText has what a text can have: paragraphs, a question in a quote, a list, numbers
// and a date, a sentence that is longer than a chunk, a pause mark and English words.
const longText = `Chuyến tàu cuối năm

Chiều ngày 30/12/2026, sân ga đông nghịt người. Minh kéo chiếc vali cũ, vừa đi vừa nhìn đồng hồ: còn đúng 15 phút nữa là tàu chạy. Trời Hà Nội lạnh 12°C, gió thổi qua mái hiên nghe rít từng cơn.

Một bà cụ ngồi cạnh cửa sổ hỏi: "Cháu về quê à? Nhà có xa không?", rồi mỉm cười đưa cho anh một quả quýt. Minh cảm ơn bà, lòng chợt thấy ấm lại.

Anh mở điện thoại, xem lại những việc phải làm trước Tết:
1. Gọi cho chị Lan
2. Gửi file báo cáo qua email
3. Mua 2,5 kg bánh và 3 hộp trà, hết khoảng 450.000 đồng

Khi con tàu từ từ lăn bánh rời khỏi thành phố với những dãy nhà cao tầng sáng đèn phía sau lưng, anh bỗng nhớ về những ngày còn bé cùng cha ra ga đón người thân trở về, nhớ mùi khói bếp bay lên từ mái nhà thấp bên bờ sông, nhớ tiếng mẹ gọi vọng ra từ trong sân mỗi khi trời sắp tối mà hai anh em vẫn còn mải chơi ngoài bãi cỏ chưa chịu về nhà.

...

Sáng hôm sau, Minh tỉnh dậy vì tiếng loa báo ga. Anh đã làm việc ở một công ty software được 4 năm, ngày nào cũng họp online, sửa bug rồi lại deploy, đến mức quên mất rằng bầu trời buổi sớm có thể đẹp đến thế!

Mẹ đứng đợi ở cuối sân ga, tóc đã bạc thêm nhiều. Bà không nói gì, chỉ nắm tay con thật chặt. Thế là đủ.`

// cutPassages is a log handler that notes which passages the engine warns of, as they
// reached the limit of their length.
type cutPassages struct {
	slog.Handler
	numbers []int64
}

func (c *cutPassages) Handle(ctx context.Context, r slog.Record) error {
	r.Attrs(func(a slog.Attr) bool {
		if a.Key == "passage" {
			c.numbers = append(c.numbers, a.Value.Int64())
		}
		return true
	})
	return c.Handler.Handle(ctx, r)
}

// take describes the passages since the last time.
func (c *cutPassages) take() string {
	numbers := c.numbers
	c.numbers = nil
	if len(numbers) == 0 {
		return "no passage cut"
	}
	return fmt.Sprintf("cut passages (the first is 0): %v", numbers)
}

// TestRealLongText measures the speed of the engine with a long text. See the start of
// this file for how to run it.
func TestRealLongText(t *testing.T) {
	e := openReal(t, false, false)
	cut := &cutPassages{Handler: e.logger.Handler()}
	e.logger = slog.New(cut)
	text := cmp.Or(os.Getenv("VIENEU_TEST_TEXT"), longText)
	start := time.Now()
	passages, err := e.prepare(t.Context(), text)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("RESULT text of %d characters in %d passages, prepared in %.1f ms", utf8.RuneCountInString(text), len(passages), 1e3*time.Since(start).Seconds())

	req := Request{Text: text, Seed: 1}
	start = time.Now()
	whole := speak(t, e, req)
	took := time.Since(start).Seconds()
	t.Logf("RESULT offline: %.1f s of audio in %.1f s, RTF %.3f, %s", seconds(whole), took, took/seconds(whole), cut.take())
	writeOut(t, "long-offline.wav", whole)

	// A listener starts with the first chunk. Each later one has to be there when the
	// audio before it ends.
	var stream []float32
	var first, last, pause time.Duration // pause is the longest time between two chunks
	wait := time.Duration(math.MinInt64)
	chunks := 0
	start = time.Now()
	err = e.SynthesizeStream(t.Context(), req, func(c Chunk) error {
		if len(c.Samples) == 0 {
			return nil
		}
		now := time.Since(start)
		if len(stream) == 0 {
			first = now
		} else {
			wait = max(wait, now-first-(&Audio{stream, sampleRate}).Duration())
			pause = max(pause, now-last)
		}
		last = now
		chunks++
		stream = append(stream, c.Samples...)
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	lead := 0 // before the first sound
	for lead+silenceWindow <= len(stream) && audio.IsSilent(stream[lead:][:silenceWindow]) {
		lead += silenceWindow
	}
	t.Logf("RESULT stream: %.1f s of audio in %.1f s, RTF %.3f, %d chunks, %s", seconds(stream), last.Seconds(), last.Seconds()/seconds(stream), chunks, cut.take())
	t.Logf("RESULT stream: first sound after %.0f ms, first chunk after %.0f ms", 1e3*(first.Seconds()+float64(lead)/sampleRate), 1e3*first.Seconds())
	if wait > 0 {
		t.Logf("RESULT stream: a listener waits up to %.0f ms for the next audio", 1e3*wait.Seconds())
	} else {
		t.Logf("RESULT stream: a listener never waits; the audio came at least %.0f ms early", -1e3*wait.Seconds())
	}
	t.Logf("RESULT stream: up to %.0f ms between two chunks, which is where a passage begins or a large chunk was made", 1e3*pause.Seconds())
	writeOut(t, "long-stream.wav", stream)

	runtime.GC()
	var m runtime.MemStats
	runtime.ReadMemStats(&m)
	t.Logf("RESULT heap in use %d MB, from the system %d MB", m.HeapInuse>>20, (m.Sys-m.HeapReleased)>>20)

	if text != longText {
		return
	}
	if r := seconds(whole) / float64(utf8.RuneCountInString(text)); r < 0.04 || r > 0.16 {
		t.Errorf("%.3f s of speech for each character", r)
	}
	if len(passages) < 6 {
		t.Errorf("%d passages", len(passages))
	}
}
