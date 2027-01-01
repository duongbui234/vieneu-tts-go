package vieneu

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"net/http"
	"os"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/duongbui234/vieneu-tts-go/internal/audio"
)

// These tests need the real model too, and find it as those of real_test.go do. This
// command measures all that there are targets for, in about a minute, on x86-64. The
// results are in the lines with TARGET.
//
//	CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd \
//		go test . -run TestEndToEnd -bench BenchmarkSynthesize -v -count=1
//
// A small or busy computer can miss a target, which is only an error with
// VIENEU_TEST_TARGETS=1. The targets are for an Intel Core i7-12700H with little else to do.

const (
	sentence = "Xin chào các bạn, hôm nay trời đẹp quá."
	// The first passage is read whole before the first sound, so this has nearly the
	// most characters that a passage can have.
	paragraph = "Buổi sáng, cả nhà dậy sớm để chuẩn bị cho chuyến đi. Mẹ nấu xôi, bố kiểm tra lại xe, còn hai anh em thì tranh " +
		"nhau xem ai được ngồi ghế trước. Đường ra biển dài hơn một trăm cây số, hai bên là những cánh đồng lúa đang chín vàng, " +
		"thơm mùi rơm mới."
	// Several passages with Vietnamese and English.
	story = "Chào buổi sáng! Hôm nay là thứ hai, ngày 4/1/2027, và cả team sẽ họp online lúc 9 giờ 30.\n" +
		"Minh mở laptop, đọc lại email của khách hàng rồi sửa nốt hai cái bug cuối cùng. Anh uống một ngụm cà phê, nhìn ra " +
		"cửa sổ và nghĩ: bao giờ thì mưa mới tạnh nhỉ?\n" +
		"Đến trưa, phiên bản mới đã chạy trên server. Mọi người rủ nhau đi ăn phở ở quán quen đầu ngõ, vừa ăn vừa kể chuyện " +
		"chuyến du lịch Đà Lạt tuần trước, và không ai nhắc đến công việc nữa."
)

// noNetwork fails the test if anything uses the network.
type noNetwork struct{ t *testing.T }

func (n noNetwork) RoundTrip(r *http.Request) (*http.Response, error) {
	n.t.Errorf("a request to %s", r.URL)
	return nil, errors.New("there is no network in this test")
}

func TestEndToEndSynthesizeStreamAndClone(t *testing.T) {
	load := loadAverage()

	// Without a network. This covers all the ways that the package has to one, as it only
	// uses http.DefaultClient, which uses this.
	network := http.DefaultTransport
	t.Cleanup(func() { http.DefaultTransport = network })
	http.DefaultTransport = noNetwork{t}

	start := time.Now()
	e := openReal(t, true, false)
	opened := time.Since(start)
	speak(t, e, Request{Text: sentence, Seed: 1}) // and the first call is not one to measure

	// A text, and the file of its speech.
	req := Request{Text: story, Voice: "xuan_vinh", Seed: 1}
	start = time.Now()
	whole := speak(t, e, req)
	wholeTook := time.Since(start)
	wantSpeech(t, "Synthesize", whole, 2)
	var file bytes.Buffer
	if err := (&Audio{whole, sampleRate}).WriteWAV(&file); err != nil {
		t.Fatal(err)
	}
	head := slices.Clone(file.Bytes()[:44])
	read, rate, err := audio.ReadWAV(&file)
	if err != nil {
		t.Fatal(err)
	}
	if channels, bits := le.Uint16(head[22:]), le.Uint16(head[34:]); rate != 48000 || channels != 1 || bits != 16 {
		t.Errorf("the WAV file has %d Hz, %d channels and %d bits", rate, channels, bits)
	}
	clamped := slices.Clone(whole)
	for i, x := range clamped {
		clamped[i] = min(max(x, -1), 1)
	}
	if d := difference(read, clamped); d > 1e-4 {
		t.Errorf("the samples of the WAV file differ by up to %v", d)
	}
	writeOut(t, "e2e-offline.wav", whole)

	// The same text as a stream.
	start = time.Now()
	stream := collect(t, e, req)
	streamTook := time.Since(start)
	wantSpeech(t, "SynthesizeStream", stream, 2)
	if r := seconds(stream) / seconds(whole); r < 0.5 || r > 2 {
		t.Errorf("a stream takes %.2f times as long as the whole", r)
	}
	writeOut(t, "e2e-stream.wav", stream)

	// A voice from a clip, which is speech of the engine with another voice.
	original := speak(t, e, Request{Text: "Sáng nay tôi đi bộ ra công viên, gặp lại mấy người bạn cũ và ngồi nói chuyện đến tận trưa.", Voice: "doan_trang", Seed: 1})
	var clip bytes.Buffer
	if err := (&Audio{slices.Concat(hush(sampleRate), original, hush(sampleRate)), sampleRate}).WriteWAV(&clip); err != nil {
		t.Fatal(err)
	}
	voice, err := e.CloneVoice(t.Context(), clip.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	if sampled := 0.08 * float64(len(voice.RefCodes)); sampled > seconds(original)+0.3 {
		t.Errorf("the voice has %.2f s of a clip with %.2f s of speech", sampled, seconds(original))
	}
	if err := e.SaveVoice("e2e", voice); err != nil {
		t.Fatal(err)
	}
	cloned := speak(t, e, Request{Text: "Từ bây giờ, chương trình sẽ đọc sách bằng giọng nói vừa được lưu lại.", Voice: "e2e", Seed: 1})
	wantSpeech(t, "a cloned voice", cloned, 2)
	same, other := cosine(voice.SpeakerEmb, embed(t, e, cloned)), cosine(voice.SpeakerEmb, embed(t, e, whole))
	t.Logf("RESULT cosine of the clip with speech of the cloned voice %.3f, and with xuan_vinh %.3f", same, other)
	if !(same > other) {
		t.Error("the cloned voice is not the one of the clip")
	}
	writeOut(t, "e2e-clone.wav", cloned)

	if !SIMDEnabled() {
		t.Log("no figures, as this build has no SIMD kernels")
		if targetsCount() {
			t.Error("VIENEU_TEST_TARGETS needs a build with SIMD kernels")
		}
		return
	}
	for text, want := range map[string][2]int{sentence: {1, 1}, paragraph: {1, 1}, story: {3, 9}} {
		if passages, err := e.prepare(t.Context(), text); err != nil || len(passages) < want[0] || len(passages) > want[1] {
			t.Errorf("%.20s... has %d passages, error %v", text, len(passages), err)
		}
	}
	if n := utf8.RuneCountInString(paragraph); n < 240 || n > 256 {
		t.Errorf("the paragraph has %d characters", n)
	}

	t.Logf("TARGET on %d CPUs, %d threads, %s, %s/%s, %s, load average %s",
		runtime.NumCPU(), e.pool.Threads(), KernelBackend(), runtime.GOOS, runtime.GOARCH, runtime.Version(), load)
	check := func(what, value string, met bool, want string) {
		verdict := "ok"
		if !met {
			verdict = "missed"
		}
		t.Logf("TARGET %-44s %8s   %-15s %s", what, value, want, verdict)
		if !met && targetsCount() {
			t.Errorf("%s: %s, want %s", what, value, want)
		}
	}
	checkRTF := func(what string, took time.Duration, speech []float32, limit float64) {
		rtf := took.Seconds() / seconds(speech)
		check("RTF of "+what, fmt.Sprintf("%.3f", rtf), rtf <= limit, fmt.Sprintf("at most %.2f", limit))
	}
	checkTime := func(what string, took, limit time.Duration, digits int) {
		check(what, fmt.Sprintf("%.*f ms", digits, 1e3*took.Seconds()), took <= limit, fmt.Sprintf("at most %d ms", limit.Milliseconds()))
	}
	checkRTF("Synthesize", wholeTook, whole, 0.50)
	checkRTF("SynthesizeStream", streamTook, stream, 0.70)
	checkTime("first audio of a sentence", firstAudio(t, e, sentence), 500*time.Millisecond, 0)
	checkTime(fmt.Sprintf("first audio of a paragraph of %d characters", utf8.RuneCountInString(paragraph)), firstAudio(t, e, paragraph), 500*time.Millisecond, 0)
	for way, took := range afterCancel(t, e, sentence, 6) {
		checkTime("from cancel to return of "+way, took, 100*time.Millisecond, 0)
	}
	// The spec says about 1 ms.
	checkTime("another voice", switchVoice(t, e, "xuan_vinh", "doan_trang"), 2*time.Millisecond, 1)
	t.Logf("TARGET %-44s %5.0f ms   for information", "load of the model", 1e3*opened.Seconds())
}

// loadAverage returns how busy the computer is, where it is easy to know.
func loadAverage() string {
	data, _ := os.ReadFile("/proc/loadavg")
	fields := strings.Fields(string(data))
	if len(fields) < 3 {
		return "unknown"
	}
	return strings.Join(fields[:3], " ")
}

// wantSpeech checks that samples could be speech of a length of more than so many seconds.
func wantSpeech(t *testing.T, what string, samples []float32, least float64) {
	t.Helper()
	sum := 0.0
	for _, x := range samples {
		sum += float64(float64(x) * float64(x))
	}
	rms := math.Sqrt(sum / float64(len(samples)))
	t.Logf("RESULT %s: %.2f s, RMS %.3f", what, seconds(samples), rms)
	if !(seconds(samples) > least) {
		t.Errorf("%s: only %.2f s", what, seconds(samples))
	}
	if !(rms > 0.01 && rms < 0.4) { // also if a sample is not finite
		t.Errorf("%s: RMS %v", what, rms)
	}
}

// median returns the one in the middle of three times.
func median(measure func(i int) time.Duration) time.Duration {
	var all [3]time.Duration
	for i := range all {
		all[i] = measure(i)
	}
	slices.Sort(all[:])
	return all[1]
}

// firstAudio returns how long a listener waits for the first audio of a text.
func firstAudio(t *testing.T, e *Engine, text string) time.Duration {
	t.Helper()
	enough := errors.New("enough")
	return median(func(i int) (first time.Duration) {
		start := time.Now()
		err := e.SynthesizeStream(t.Context(), Request{Text: text, Seed: uint64(i + 1)}, func(c Chunk) error {
			first = time.Since(start)
			return enough
		})
		if err != enough {
			t.Fatal(err)
		}
		return first
	})
}

// switchVoice returns how long it takes to get a voice that has not been used yet, without
// the time for the disk.
func switchVoice(t *testing.T, e *Engine, used ...string) time.Duration {
	t.Helper()
	names, err := voiceNames(e.voices.presets)
	if err != nil {
		t.Fatal(err)
	}
	names = slices.DeleteFunc(names, func(name string) bool { return slices.Contains(used, name) })
	if len(names) < 3 {
		t.Fatalf("%d voices to switch to in %s, want 3", len(names), e.voices.presets)
	}
	return median(func(i int) time.Duration {
		if _, err := readVoice(e.voices.presets, names[i], false); err != nil { // so that the system has the files in memory
			t.Fatal(err)
		}
		start := time.Now()
		if _, err := e.voiceOf(t.Context(), &Request{Voice: names[i]}); err != nil {
			t.Fatal(err)
		}
		return time.Since(start)
	})
}

// BenchmarkSynthesizeOffline also reports the RTF, which is the time for a second of speech.
func BenchmarkSynthesizeOffline(b *testing.B) {
	e := openReal(b, false, false)
	speak(b, e, Request{Text: sentence, Seed: 1})
	spoken := 0.0
	for b.Loop() {
		spoken += seconds(speak(b, e, Request{Text: paragraph, Seed: 1}))
	}
	b.ReportMetric(b.Elapsed().Seconds()/spoken, "RTF")
}

// BenchmarkSynthesizeStream also reports the RTF, and when a listener hears the first of it.
func BenchmarkSynthesizeStream(b *testing.B) {
	e := openReal(b, false, false)
	speak(b, e, Request{Text: sentence, Seed: 1})
	spoken, first := 0.0, 0.0
	for b.Loop() {
		start := time.Now()
		err := e.SynthesizeStream(b.Context(), Request{Text: paragraph, Seed: 1}, func(c Chunk) error {
			if c.Index == 0 {
				first += time.Since(start).Seconds()
			}
			spoken += seconds(c.Samples)
			return nil
		})
		if err != nil {
			b.Fatal(err)
		}
	}
	b.ReportMetric(b.Elapsed().Seconds()/spoken, "RTF")
	b.ReportMetric(1e3*first/float64(b.N), "ms-to-first-audio")
}
