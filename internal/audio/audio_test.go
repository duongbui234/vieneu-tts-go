package audio

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"testing/iotest"
	"time"
)

// Helpers.

func readFile(t testing.TB, name string) []byte {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", name))
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func readS16(t testing.TB, name string) []float32 {
	b := readFile(t, name)
	out := make([]float32, len(b)/2)
	for i := range out {
		out[i] = float32(int16(binary.LittleEndian.Uint16(b[2*i:]))) / 32768
	}
	return out
}

func readF32(t testing.TB, name string) []float32 {
	b := readFile(t, name)
	out := make([]float32, len(b)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return out
}

func wantClose(t *testing.T, name string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: got %d samples, want %d", name, len(got), len(want))
	}
	for i := range got {
		if d := math.Abs(float64(got[i]) - float64(want[i])); !(d <= tol) {
			t.Fatalf("%s: [%d] = %v, want %v (tolerance %g)", name, i, got[i], want[i], tol)
		}
	}
}

func wantFinite(t *testing.T, name string, x []float32) {
	t.Helper()
	for i, v := range x {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("%s: [%d] = %v", name, i, v)
		}
	}
}

// wantFullScale checks that x is in [-1, 1], which NaN is not.
func wantFullScale(t *testing.T, name string, x []float32) {
	t.Helper()
	for i, v := range x {
		if !(v >= -1 && v <= 1) {
			t.Fatalf("%s: [%d] = %v is outside [-1, 1]", name, i, v)
		}
	}
}

func sine(sampleRate int, sec, hz, amp float64) []float32 {
	out := make([]float32, int(math.Round(sec*float64(sampleRate))))
	for i := range out {
		out[i] = float32(amp * math.Sin(2*math.Pi*hz*float64(i)/float64(sampleRate)))
	}
	return out
}

// glottal is a train of smoothed pulses, 30% of each period open.
func glottal(sampleRate int, sec, hz float64) []float32 {
	out := make([]float32, int(sec*float64(sampleRate)))
	for i := range out {
		_, u := math.Modf(float64(i) * hz / float64(sampleRate))
		if u < 0.3 {
			s := math.Sin(math.Pi * u / 0.3)
			out[i] = float32(0.6 * s * s * (1 - 2*u))
		}
	}
	return out
}

// period returns the lag in [lo, hi] with the highest normalized correlation
// in the middle of x.
func period(x []float32, lo, hi int) int {
	const win = 4096
	a := x[len(x)/2-win/2:]
	best, bestR := 0, math.Inf(-1)
	for lag := lo; lag <= hi; lag++ {
		var dot, e float64
		for i := range win {
			dot += float64(a[i]) * float64(a[i+lag])
			e += float64(a[i+lag]) * float64(a[i+lag])
		}
		if r := dot / math.Sqrt(e+1e-12); r > bestR {
			best, bestR = lag, r
		}
	}
	return best
}

func maxStep(x []float32) (m float64) {
	for i := 1; i < len(x); i++ {
		m = max(m, math.Abs(float64(x[i])-float64(x[i-1])))
	}
	return m
}

func chunk(id string, size uint32, body []byte) []byte {
	b := binary.LittleEndian.AppendUint32([]byte(id), size)
	b = append(b, body...)
	if len(body)%2 == 1 {
		b = append(b, 0)
	}
	return b
}

func fmtBody(tag, channels, rate, bits int) []byte {
	frame := channels * bits / 8
	b := binary.LittleEndian.AppendUint16(nil, uint16(tag))
	b = binary.LittleEndian.AppendUint16(b, uint16(channels))
	b = binary.LittleEndian.AppendUint32(b, uint32(rate))
	b = binary.LittleEndian.AppendUint32(b, uint32(rate*frame))
	b = binary.LittleEndian.AppendUint16(b, uint16(frame))
	return binary.LittleEndian.AppendUint16(b, uint16(bits))
}

// extensible turns the fields of fmtBody into a WAVE_FORMAT_EXTENSIBLE body.
func extensible(tag, channels, rate, bits int) []byte {
	b := fmtBody(0xFFFE, channels, rate, bits)
	b = append(b, 22, 0, byte(bits), 0, 3, 0, 0, 0, byte(tag), byte(tag>>8))
	return append(b, 0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xAA, 0, 0x38, 0x9B, 0x71)
}

func riff(chunks ...[]byte) []byte {
	body := append([]byte("WAVE"), bytes.Join(chunks, nil)...)
	return append(binary.LittleEndian.AppendUint32([]byte("RIFF"), uint32(len(body))), body...)
}

func wav(format, data []byte) []byte {
	return riff(chunk("fmt ", uint32(len(format)), format), chunk("data", uint32(len(data)), data))
}

func s16(v ...int16) (b []byte) {
	for _, x := range v {
		b = binary.LittleEndian.AppendUint16(b, uint16(x))
	}
	return b
}

func f32(v ...float32) (b []byte) {
	for _, x := range v {
		b = binary.LittleEndian.AppendUint32(b, math.Float32bits(x))
	}
	return b
}

// WAV.

func TestWAVRoundTripMonoStereoAndFloat32(t *testing.T) {
	src := sine(48000, 0.5, 440, 0.8)
	var buf bytes.Buffer
	if err := WriteWAV16(&buf, src, 48000); err != nil {
		t.Fatal(err)
	}
	if want := 44 + 2*len(src); buf.Len() != want {
		t.Fatalf("file has %d bytes, want %d", buf.Len(), want)
	}
	if got, want := buf.Bytes()[:44], append(wav(fmtBody(1, 1, 48000, 16), nil)[:40], 0x80, 0xBB, 0, 0); !bytes.Equal(got[8:], want[8:]) {
		t.Errorf("header % x, want % x", got, want)
	}
	if got := binary.LittleEndian.Uint32(buf.Bytes()[4:]); int(got) != buf.Len()-8 {
		t.Errorf("RIFF size %d, want %d", got, buf.Len()-8)
	}
	raw := slices.Clone(buf.Bytes())
	got, rate, err := ReadWAV(iotest.OneByteReader(&buf))
	if err != nil || rate != 48000 {
		t.Fatalf("rate %d, error %v", rate, err)
	}
	wantClose(t, "round trip", got, src, 1.0/32768+0.5/32767)

	got, rate, err = ReadWAV(bytes.NewReader(wav(fmtBody(3, 2, 8000, 32), f32(0.5, -0.25, 1, 1, -1.5, 0.5))))
	if err != nil || rate != 8000 {
		t.Fatalf("rate %d, error %v", rate, err)
	}
	wantClose(t, "stereo float", got, []float32{0.125, 1, -0.5}, 0)

	for n := range 44 {
		if _, _, err := ReadWAV(bytes.NewReader(raw[:n])); err == nil {
			t.Errorf("no error for a file cut after %d bytes", n)
		} else if !strings.HasPrefix(err.Error(), "audio: ") {
			t.Errorf("error %q has no package prefix", err)
		}
	}
}

func TestReadWAVLayouts(t *testing.T) {
	pcm := fmtBody(1, 1, 16000, 16)
	two := s16(16384, -32768)
	want := []float32{0.5, -1}
	for _, c := range []struct {
		name string
		file []byte
		want []float32
	}{
		{"plain", wav(pcm, two), want},
		{"odd unknown chunk first", riff(chunk("LIST", 3, []byte("abc")), chunk("fmt ", 16, pcm), chunk("fact", 4, []byte("1234")), chunk("data", 4, two)), want},
		{"fmt with extra bytes", wav(append(slices.Clone(pcm), 0, 0), two), want},
		{"chunk after data", append(wav(pcm, two), chunk("LIST", 4, []byte("tail"))...), want},
		{"extensible PCM, 3 channels", wav(extensible(1, 3, 16000, 16), s16(16384, 0, -16384, 32767, 32767, 32767)), []float32{0, 32767.0 / 32768}},
		{"extensible float", wav(extensible(3, 1, 16000, 32), f32(0.5, -1)), want},
		{"streamed, size unknown", riff(chunk("fmt ", 16, pcm), chunk("data", 0xFFFFFFFF, two)), want},
		{"data size beyond the end", riff(chunk("fmt ", 16, pcm), chunk("data", 1<<31, two)), want},
		{"incomplete last frame", wav(fmtBody(1, 2, 16000, 16), s16(16384, 16384, 1)), []float32{0.5}},
		{"half a sample at the end", wav(pcm, append(slices.Clone(two), 7)), want},
		{"no samples", wav(pcm, nil), nil},
		{"less than one frame", wav(fmtBody(3, 2, 16000, 32), f32(0.5)), nil},
		{"float overshoot is clamped", wav(fmtBody(3, 1, 16000, 32), f32(1.0001, -1.25, 8, -8, 1)), []float32{1, -1, 1, -1, 1}},
		{"clamped after the mixdown", wav(fmtBody(3, 2, 16000, 32), f32(1.5, -0.5, -8, 2)), []float32{0.5, -1}},
	} {
		got, rate, err := ReadWAV(bytes.NewReader(c.file))
		if err != nil || rate != 16000 || !slices.Equal(got, c.want) {
			t.Errorf("%s: got %v at %d Hz, error %v, want %v", c.name, got, rate, err, c.want)
		}
	}
}

func TestReadWAVErrors(t *testing.T) {
	badGUID := extensible(1, 1, 16000, 16)
	badGUID[39]++
	nan := float32(math.NaN())
	above8 := math.Nextafter32(8, 9)
	for _, c := range []struct {
		name, want string
		file       []byte
	}{
		{"empty", "EOF", nil},
		{"not RIFF", "RIFF", []byte("ID3\x04 this is an mp3 file, honest")},
		{"not WAVE", "WAVE", []byte("RIFF\x10\x00\x00\x00AVI LIST0000")},
		{"no data chunk", "no data chunk", riff(chunk("fmt ", 16, fmtBody(1, 1, 16000, 16)))},
		{"data before fmt", "before", riff(chunk("data", 2, s16(1)), chunk("fmt ", 16, fmtBody(1, 1, 16000, 16)))},
		{"short fmt", "fmt", riff(chunk("fmt ", 14, make([]byte, 14)), chunk("data", 0, nil))},
		{"forged chunk size", "truncated", riff(chunk("junk", 0xFFFFFFF0, []byte("abcd")))},
		{"24-bit", "24-bit PCM", wav(fmtBody(1, 1, 16000, 24), nil)},
		{"8-bit", "8-bit PCM", wav(fmtBody(1, 1, 16000, 8), nil)},
		{"64-bit float", "64-bit IEEE float", wav(fmtBody(3, 1, 16000, 64), nil)},
		{"ADPCM", "ADPCM", wav(fmtBody(2, 1, 16000, 4), nil)},
		{"unknown tag", "0x1234", wav(fmtBody(0x1234, 1, 16000, 16), nil)},
		{"extensible 24-bit", "24-bit PCM", wav(extensible(1, 1, 16000, 24), nil)},
		{"extensible with another GUID", "extensible", wav(badGUID, nil)},
		{"extensible without extension", "extensible", wav(fmtBody(0xFFFE, 1, 16000, 16), nil)},
		{"no channels", "channel", wav(fmtBody(1, 0, 16000, 16), nil)},
		{"7999 Hz", "7999", wav(fmtBody(1, 1, 7999, 16), nil)},
		{"384001 Hz", "384001", wav(fmtBody(1, 1, 384001, 16), nil)},
		{"NaN sample", "finite", wav(fmtBody(3, 1, 16000, 32), f32(0, nan))},
		{"opposite infinities", "finite", wav(fmtBody(3, 2, 16000, 32), f32(float32(math.Inf(1)), float32(math.Inf(-1))))},
		{"int16 values stored as floats", "not scaled to [-1, 1]", wav(fmtBody(3, 1, 16000, 32), f32(0, 12000, -32768))},
		{"just above 8", "not scaled to [-1, 1]", wav(fmtBody(3, 1, 16000, 32), f32(above8))},
		{"just below -8", "not scaled to [-1, 1]", wav(fmtBody(3, 1, 16000, 32), f32(-above8))},
		{"huge samples that cancel out", "not scaled to [-1, 1]", wav(fmtBody(3, 2, 16000, 32), f32(math.MaxFloat32, -math.MaxFloat32))},
	} {
		got, _, err := ReadWAV(bytes.NewReader(c.file))
		if err == nil || !strings.Contains(err.Error(), c.want) || got != nil {
			t.Errorf("%s: got %d samples, error %v, want one with %q", c.name, len(got), err, c.want)
		}
		if strings.Contains(c.want, "-bit") && !strings.Contains(err.Error(), "16-bit PCM") {
			t.Errorf("%s: error %q does not say what is supported", c.name, err)
		}
	}
	boom := errors.New("boom")
	file := wav(fmtBody(1, 1, 16000, 16), make([]byte, 100))
	for _, n := range []int{5, 15, 30, 60} {
		r := io.MultiReader(bytes.NewReader(file[:n]), iotest.ErrReader(boom))
		if _, _, err := ReadWAV(r); !errors.Is(err, boom) {
			t.Errorf("read error after %d bytes became %v", n, err)
		}
	}
}

func FuzzReadWAV(f *testing.F) {
	f.Add(wav(fmtBody(1, 1, 16000, 16), s16(1, 2, 3)))
	f.Add(wav(fmtBody(3, 2, 48000, 32), f32(0.5, 0.25, -1, 1)))
	f.Add(wav(extensible(3, 1, 8000, 32), f32(1)))
	f.Add(riff(chunk("LIST", 3, []byte("abc")), chunk("fmt ", 16, fmtBody(1, 65535, 8000, 16)), chunk("data", 0xFFFFFFFF, s16(1, 2))))
	f.Add(wav(fmtBody(0xFFFE, 1, 16000, 16), nil))
	f.Fuzz(func(t *testing.T, file []byte) {
		samples, rate, err := ReadWAV(bytes.NewReader(file))
		if err != nil {
			if samples != nil || rate != 0 {
				t.Fatalf("got %d samples at %d Hz with error %v", len(samples), rate, err)
			}
			return
		}
		if rate < 8000 || rate > 384000 || 2*len(samples) > len(file) {
			t.Fatalf("got %d samples at %d Hz from %d bytes", len(samples), rate, len(file))
		}
		wantFullScale(t, "samples", samples)
	})
}

// The loudest file that ReadWAV accepts must stay finite all the way.
func TestLoudFloatWAVStaysFinite(t *testing.T) {
	for _, half := range []int{1, 50} { // samples between sign changes: 22050 and 441 Hz
		stored := make([]float32, 44100)
		for i := range stored {
			stored[i] = 8
			if i/half%2 == 1 {
				stored[i] = -8
			}
		}
		x, rate, err := ReadWAV(bytes.NewReader(wav(fmtBody(3, 1, 44100, 32), f32(stored...))))
		if err != nil || rate != 44100 || len(x) != 44100 {
			t.Fatalf("got %d samples at %d Hz, error %v", len(x), rate, err)
		}
		wantFullScale(t, "read", x)
		x = ResampleSinc(x, rate, 16000)
		wantFinite(t, "resampled", x)
		for _, speed := range []float64{0.6, 1.5} {
			y, err := TimeScale(x, 16000, speed)
			if err != nil || len(y) == 0 {
				t.Fatalf("speed %v: got %d samples, error %v", speed, len(y), err)
			}
			wantFinite(t, "scaled", y)
			wantFinite(t, "crossfaded", CrossfadeAppend(slices.Clone(y), y, 320))
		}
	}
}

func TestEncodePCM16LE(t *testing.T) {
	inf := float32(math.Inf(1))
	in := []float32{0, 1, -1, 2, -2, inf, -inf, float32(math.NaN()), 0.5, -0.5, 1.4 / 32767, 1.6 / 32767}
	want := append([]byte("ab"), s16(0, 32767, -32767, 32767, -32767, 32767, -32767, 0, 16384, -16384, 1, 2)...)
	if got := EncodePCM16LE([]byte("ab"), in); !bytes.Equal(got, want) {
		t.Errorf("got % x\nwant % x", got, want)
	}
	dst := make([]byte, 0, 2*len(in))
	if n := testing.AllocsPerRun(10, func() { EncodePCM16LE(dst, in) }); n != 0 {
		t.Errorf("%v allocations with enough capacity", n)
	}
}

func TestWriteWAV16Errors(t *testing.T) {
	for _, rate := range []int{-1, 0, 7999, 384001} {
		if err := WriteWAV16(io.Discard, nil, rate); err == nil {
			t.Errorf("no error for %d Hz", rate)
		}
	}
	// The sizes in the header are 32 bits: 36 + 2n must fit.
	if _, err := wavHeader((math.MaxUint32-36)/2, 48000); err != nil {
		t.Error(err)
	}
	if _, err := wavHeader((math.MaxUint32-36)/2+1, 48000); err == nil {
		t.Error("no error for data beyond 4 GiB")
	}
	if err := WriteWAV16(iotest.TruncateWriter(io.Discard, 0), nil, 48000); err != nil {
		t.Error(err)
	}
	pr, pw := io.Pipe()
	pr.CloseWithError(io.ErrUnexpectedEOF)
	if err := WriteWAV16(pw, make([]float32, 9), 48000); !errors.Is(err, io.ErrUnexpectedEOF) {
		t.Errorf("write error became %v", err)
	}
}

// Trimming.

func TestTrimSilenceAndTrimRefAudio(t *testing.T) {
	const sr = 48000
	quiet := make([]float32, sr/2)
	x := slices.Concat(quiet, sine(sr, 2, 220, 0.5), quiet)
	got := TrimSilence(x, sr)
	if sec := float64(len(got)) / sr; math.Abs(sec-2.02) > 0.011 {
		t.Errorf("TrimSilence left %.3f s, want about 2.02", sec)
	}
	if !slices.Equal(got, x[sr/2-480:][:len(got)]) {
		t.Error("TrimSilence does not keep 10 ms before the sound")
	}
	if cap(got) != len(got) {
		t.Error("appending to the result would overwrite the input")
	}

	// 12 s with a valley at 6.0 s: quiet for 0.4 s, not digital silence.
	x = sine(sr, 12, 180, 0.5)
	for i := sr * 58 / 10; i < sr*62/10; i++ {
		x[i] *= 0.002
	}
	before := slices.Clone(x)
	got = TrimRefAudio(x, sr, 8)
	if sec := float64(len(got)) / sr; sec < 5.8 || sec > 6.2 {
		t.Errorf("TrimRefAudio cut at %.3f s, want near 6.0", sec)
	}
	if !slices.Equal(x, before) {
		t.Error("TrimRefAudio changed its input")
	}
	if got[len(got)-1] != 0 {
		t.Errorf("the cut ends at %v, want a fade to 0", got[len(got)-1])
	}

	for _, n := range []int{0, 1, 479, 480, sr} {
		if got := TrimSilence(make([]float32, n), sr); len(got) != 0 {
			t.Errorf("TrimSilence kept %d of %d zeros", len(got), n)
		}
		if got := TrimRefAudio(make([]float32, n), sr, 8); len(got) != 0 {
			t.Errorf("TrimRefAudio kept %d of %d zeros", len(got), n)
		}
	}
}

func TestTrimRefAudioLimit(t *testing.T) {
	const sr = 16000
	speech := sine(sr, 12, 180, 0.5)
	inf, nan := math.Inf(1), math.NaN()
	for _, maxSec := range []float64{0.001, 0.02, 0.05, 1, 3.2, 3.21, 3.25, 4, 7.99, 8, 11.99} {
		got := TrimRefAudio(speech, sr, maxSec)
		if limit := int(math.Round(maxSec * sr)); len(got) == 0 || len(got) > limit {
			t.Errorf("maxSec %v: got %d samples, want 1 to %d", maxSec, len(got), limit)
		}
		wantFinite(t, "trimmed", got)
	}
	// A valley just below the limit leaves no room for the silent tail.
	late := sine(sr, 12, 180, 0.5)
	for i := 78 * sr / 10; i < 8*sr; i++ {
		late[i] *= 0.3
	}
	if got := TrimRefAudio(late, sr, 8); len(got) > 8*sr || len(got) < 76*sr/10 || got[len(got)-1] != 0 {
		t.Errorf("late valley: got %d samples ending in %v", len(got), got[len(got)-1])
	}
	for _, maxSec := range []float64{12, 30, inf} {
		got := TrimRefAudio(speech, sr, maxSec)
		if !slices.Equal(got, speech) {
			t.Errorf("maxSec %v: %d of %d samples left", maxSec, len(got), len(speech))
		}
		got[0] = 9
		if speech[0] == 9 {
			t.Error("the result aliases the input")
		}
	}
	for _, maxSec := range []float64{0, -1, -inf, nan} {
		if got := TrimRefAudio(speech, sr, maxSec); len(got) != 0 {
			t.Errorf("maxSec %v: got %d samples, want none", maxSec, len(got))
		}
	}
}

// Resampling and filterbank.

func TestResampleSincAndKaldiFbank(t *testing.T) {
	in := sine(48000, 1, 440, 0.5)
	out := ResampleSinc(in, 48000, 16000)
	if len(out) != 16000 {
		t.Fatalf("got %d samples, want 16000", len(out))
	}
	// Away from the edges the result is the same sine, so its peak is at 440 Hz.
	want := sine(16000, 1, 440, 0.5)
	wantClose(t, "440 Hz", out[200:15800], want[200:15800], 1e-4)

	frames, feats, err := KaldiFbank80(out)
	if err != nil || frames != 98 || len(feats) != 98*80 {
		t.Fatalf("got %d frames, %d values, error %v", frames, len(feats), err)
	}
	wantFinite(t, "fbank", feats)
	wantZeroMean(t, feats)
}

func wantZeroMean(t *testing.T, feats []float32) {
	t.Helper()
	for m := range 80 {
		var sum float64
		for i := m; i < len(feats); i += 80 {
			sum += float64(feats[i])
		}
		if mean := sum / float64(len(feats)/80); !(math.Abs(mean) < 1e-5) {
			t.Errorf("mel bin %d has mean %v", m, mean)
		}
	}
}

func TestResampleSincLengthsAndRates(t *testing.T) {
	for _, r := range [][2]int{{8000, 48000}, {44100, 48000}, {44100, 16000}, {48000, 16000}, {22050, 16000}, {47999, 48000}, {384000, 8000}} {
		src, dst := r[0], r[1]
		in := sine(src, 0.25, 440, 0.5)
		out := ResampleSinc(in, src, dst)
		if want := int(math.Round(float64(len(in)) * float64(dst) / float64(src))); len(out) != want {
			t.Errorf("%d -> %d: got %d samples, want %d", src, dst, len(out), want)
			continue
		}
		edge := dst / 50
		want := sine(dst, 0.25, 440, 0.5)
		wantClose(t, "resampled sine", out[edge:len(out)-edge], want[edge:len(out)-edge], 1e-4)
		// Weights are normalised, so a constant stays one up to the edges.
		for i, v := range ResampleSinc(slices.Repeat([]float32{0.25}, 500), src, dst) {
			if math.Abs(float64(v)-0.25) > 1e-6 {
				t.Errorf("%d -> %d: constant 0.25 became %v at %d", src, dst, v, i)
				break
			}
		}
	}
	in := []float32{1, 2, 3}
	same := ResampleSinc(in, 48000, 48000)
	if !slices.Equal(same, in) || &same[0] == &in[0] {
		t.Error("equal rates must return a copy")
	}
	if got := ResampleSinc([]float32{0.5}, 48000, 8000); len(got) != 1 || got[0] != 0.5 {
		t.Errorf("one sample became %v", got)
	}
	if len(ResampleSinc(nil, 48000, 16000))+len(ResampleSinc(in, 0, 16000))+len(ResampleSinc(in, 48000, -1)) != 0 {
		t.Error("no input or a bad rate must give no output")
	}
}

// Time scaling.

func TestTimeScaleAndStreamTimeScaler(t *testing.T) {
	const sr, hz = 48000, 150
	src := glottal(sr, 2, hz)
	unity, err := TimeScale(src, sr, 1)
	if err != nil || !slices.Equal(unity, src) || &unity[0] == &src[0] {
		t.Errorf("speed 1 must return an exact copy (error %v)", err)
	}
	for _, speed := range []float64{0.5, 0.6, 0.75, 0.9, 1.25, 1.5, 2} {
		out, err := TimeScale(src, sr, speed)
		if err != nil {
			t.Fatal(err)
		}
		wantFinite(t, "scaled", out)
		if want := float64(len(src)) / speed; math.Abs(float64(len(out))-want) > 0.05*sr {
			t.Errorf("speed %v: got %d samples, want about %.0f", speed, len(out), want)
		}
		if p := period(out, 200, 500); p < 318 || p > 322 {
			t.Errorf("speed %v: pitch period %d samples, want 320", speed, p)
		}
		if got, limit := maxStep(out), 1.05*maxStep(src); got > limit {
			t.Errorf("speed %v: click of %v, source moves at most %v", speed, got, limit)
		}
		s, err := NewStreamTimeScaler(sr, speed)
		if err != nil {
			t.Fatal(err)
		}
		var streamed []float32
		for c := range slices.Chunk(src, 3840) {
			streamed = append(streamed, s.Push(c)...)
		}
		if streamed = append(streamed, s.Flush()...); !slices.Equal(streamed, out) {
			t.Errorf("speed %v: 80 ms chunks differ from the batch result", speed)
		}
	}
}

func TestStreamTimeScalerAnyChunking(t *testing.T) {
	src := readS16(t, "voice_24k.s16")
	for _, speed := range []float64{0.5, 0.8, 1, 1.3, 2} {
		want, err := TimeScale(src, 24000, speed)
		if err != nil {
			t.Fatal(err)
		}
		s, err := NewStreamTimeScaler(24000, speed)
		if err != nil {
			t.Fatal(err)
		}
		// One scaler for all runs: Flush must leave no state behind.
		for _, sizes := range [][]int{{1}, {311, 977, 0, 1920, 4096, 5}, {len(src)}} {
			var pieces [][]float32
			for off, i := 0, 0; off < len(src); i++ {
				n := min(sizes[i%len(sizes)], len(src)-off)
				in := slices.Clone(src[off : off+n])
				pieces = append(pieces, s.Push(in))
				clear(in) // the caller may reuse its buffer
				off += n
			}
			pieces = append(pieces, s.Flush())
			if !slices.Equal(slices.Concat(pieces...), want) {
				t.Errorf("speed %v, chunks %v: differs from the batch result", speed, sizes)
			}
			if got := s.Flush(); len(got) != 0 {
				t.Errorf("speed %v: second Flush returned %d samples", speed, len(got))
			}
		}
	}
}

func TestZeroStreamTimeScalerCopies(t *testing.T) {
	src := sine(16000, 0.5, 150, 0.5)
	done := make(chan []float32, 1)
	go func() {
		var s StreamTimeScaler
		out := slices.Concat(s.Push(src[:3000]), s.Push(nil), s.Push(src[3000:]))
		done <- append(out, s.Flush()...)
	}()
	select {
	case got := <-done:
		if !slices.Equal(got, src) {
			t.Errorf("got %d samples, want a copy of all %d", len(got), len(src))
		}
	case <-time.After(10 * time.Second):
		t.Fatal("Push on a zero value hangs")
	}
}

func TestStreamTimeScalerAllocations(t *testing.T) {
	src := readS16(t, "voice_24k.s16")
	for _, speed := range []float64{0.6, 1.5} {
		s, err := NewStreamTimeScaler(24000, speed)
		if err != nil {
			t.Fatal(err)
		}
		s.Push(src) // grows the buffer
		// Only the returned slice is new, however many frames are analyzed.
		if n := testing.AllocsPerRun(5, func() { s.Push(src[:12000]) }); n > 1 {
			t.Errorf("speed %v: %v allocations per Push, want 1", speed, n)
		}
	}
}

func TestCrossfadeAppend(t *testing.T) {
	ones := func(n int, v float32) []float32 { return slices.Repeat([]float32{v}, n) }
	got := CrossfadeAppend(ones(100, 1), ones(100, 0), 40)
	if len(got) != 160 {
		t.Fatalf("got %d samples, want 160", len(got))
	}
	for i := range 40 {
		want := 0.5 + 0.5*math.Cos(math.Pi*(float64(i)+0.5)/40)
		if d := math.Abs(float64(got[60+i]) - want); d > 1e-6 {
			t.Errorf("gain %v at %d, want %v", got[60+i], i, want)
		}
	}
	// The gains sum to 1, so equal signals pass unchanged.
	wantClose(t, "equal signals", CrossfadeAppend(ones(50, 0.3), ones(50, 0.3), 30), ones(70, 0.3), 0)
	for _, c := range []struct{ dst, next, fade, want int }{
		{10, 10, 0, 20}, {10, 10, -5, 20}, {10, 4, 100, 10}, {3, 10, 100, 10}, {0, 5, 3, 5}, {5, 0, 3, 5}, {0, 0, 3, 0},
	} {
		if got := CrossfadeAppend(ones(c.dst, 1), ones(c.next, 1), c.fade); !slices.Equal(got, ones(c.want, 1)) {
			t.Errorf("%+v: got %v", c, got)
		}
	}
	next := ones(8, 0)
	dst := CrossfadeAppend(ones(8, 1), next, 8)
	dst[0] = 5
	if next[0] != 0 {
		t.Error("the result aliases next")
	}
}

// Degenerate input.

func TestDegenerateWAVAndSpeedInputs(t *testing.T) {
	src := sine(48000, 0.3, 150, 0.5)
	for _, speed := range []float64{0.49, 2.01, 0, -1, math.Nextafter(0.5, 0), math.Nextafter(2, 3), math.NaN(), math.Inf(1), math.Inf(-1)} {
		if out, err := TimeScale(src, 48000, speed); err == nil || out != nil {
			t.Errorf("TimeScale accepts speed %v", speed)
		}
		if s, err := NewStreamTimeScaler(48000, speed); err == nil || s != nil {
			t.Errorf("NewStreamTimeScaler accepts speed %v", speed)
		}
	}
	for _, rate := range []int{-1, 0, 7999, 384001} {
		if _, err := TimeScale(src, rate, 1.5); err == nil {
			t.Errorf("TimeScale accepts %d Hz", rate)
		}
	}
	for _, speed := range []float64{0.999, 1.001} {
		if out, err := TimeScale(src, 48000, speed); err != nil || !slices.Equal(out, src) {
			t.Errorf("speed %v is not a copy (error %v)", speed, err)
		}
	}
	for _, speed := range []float64{0.5, 2} {
		// Nothing, one sample, less than one analysis window, 50 ms, silence.
		for _, in := range [][]float32{nil, {0.5}, src[:100], src[:2400], src, make([]float32, 48000)} {
			out, err := TimeScale(in, 48000, speed)
			if err != nil || len(in) > 0 && len(out) == 0 {
				t.Errorf("speed %v, %d samples: got %d, error %v", speed, len(in), len(out), err)
			}
			wantFinite(t, "scaled", out)
		}
		silence, _ := TimeScale(make([]float32, 48000), 48000, speed)
		if want := 48000 / speed; math.Abs(float64(len(silence))-want) > 2400 {
			t.Errorf("speed %v: 1 s of silence became %d samples", speed, len(silence))
		}
	}

	for _, n := range []int{0, 1, 399} {
		frames, feats, err := KaldiFbank80(make([]float32, n))
		if err == nil || !strings.Contains(err.Error(), "400") || frames != 0 || feats != nil {
			t.Errorf("KaldiFbank80 of %d samples: %d frames, error %v", n, frames, err)
		}
	}
	for name, in := range map[string][]float32{
		"one frame":     sine(16000, 0.025, 440, 0.5),
		"silence":       make([]float32, 16000),
		"constant":      slices.Repeat([]float32{1}, 16000),
		"huge but real": slices.Repeat([]float32{math.MaxFloat32, -math.MaxFloat32, 0}, 2000),
	} {
		frames, feats, err := KaldiFbank80(in)
		if want := 1 + (len(in)-400)/160; err != nil || frames != want || len(feats) != want*80 {
			t.Errorf("%s: %d frames, error %v", name, frames, err)
		}
		wantFinite(t, name, feats)
		if name != "huge but real" { // whose logs are too large for the tolerance
			wantZeroMean(t, feats)
		}
	}
}

func TestResampleSincResponse(t *testing.T) {
	for _, r := range [][2]int{{24000, 16000}, {44100, 16000}, {48000, 16000}, {16000, 48000}} {
		src, dst := r[0], r[1]
		for _, hz := range []float64{4000, 7200, 8200} { // 0.5, 0.9 and 1.025 of the lower Nyquist
			if hz > float64(src)/2 {
				continue
			}
			want := sine(dst, 0.25, hz, 1)
			if hz > 8000 {
				clear(want) // the tolerance is -100 dB
			}
			got := ResampleSinc(sine(src, 0.25, hz, 1), src, dst)
			edge := dst / 50
			wantClose(t, fmt.Sprintf("%d -> %d, %v Hz", src, dst, hz), got[edge:len(got)-edge], want[edge:len(got)-edge], 1e-5)
		}
	}
}

// Parity with soxr and VieNeu-TTS-Rust: see testdata/README.md.

func TestReferenceResample(t *testing.T) {
	for _, c := range []struct {
		rate int
		tol  float64 // in the pass band
	}{
		{24000, 1e-6},
		{44100, 5e-4}, // soxr itself loses 0.06% at 6.8 kHz here
		{48000, 1e-6},
	} {
		sweep := make([]float32, c.rate/5) // 0 to 10 kHz
		for i := range sweep {
			sec := float64(i) / float64(c.rate)
			sweep[i] = float32(0.5 * math.Sin(2*math.Pi*25000*sec*sec))
		}
		name := fmt.Sprintf("resample_%d_16k.f32", c.rate)
		got, want := ResampleSinc(sweep, c.rate, 16000), readF32(t, name)
		// The largest differences are between 7.2 and 8 kHz, where the filters
		// fall at slightly different speeds. Those at the ends are smaller: soxr
		// takes zeros for missing input, ResampleSinc raises the other weights.
		wantClose(t, name, got, want, 2.5e-3)
		// Past the reach of the start and up to 6.9 kHz.
		wantClose(t, name+", pass band", got[97:2200], want[97:2200], c.tol)
	}
}

// The tolerances from here on are for math functions that round differently and
// for the multiply-adds that ARM64 fuses outside the hot loops.

func TestReferenceFbank(t *testing.T) {
	// The first 16000 samples, taken as 16 kHz audio.
	frames, feats, err := KaldiFbank80(readS16(t, "voice_24k.s16")[:16000])
	if err != nil || frames != 98 {
		t.Fatalf("%d frames, error %v", frames, err)
	}
	// The reference rounds to float32 on the way, which shows in bins far below
	// the loudest one.
	wantClose(t, "fbank", feats, readF32(t, "fbank.f32"), 1e-3)
}

func TestReferenceTimeScale(t *testing.T) {
	in := readS16(t, "voice_24k.s16")
	for _, c := range []struct {
		speed float64
		file  string
	}{{0.6, "wsola_0.6.s16"}, {0.8, "wsola_0.8.s16"}, {1.5, "wsola_1.5.s16"}} {
		got, err := TimeScale(in, 24000, c.speed)
		if err != nil {
			t.Fatal(err)
		}
		// The file is rounded to 16 bits. One wrong lag shifts everything after
		// it, which is far outside this tolerance.
		wantClose(t, c.file, got, readS16(t, c.file), 0.51/32768)
	}
}

func TestReferenceTrim(t *testing.T) {
	voice := readS16(t, "voice_24k.s16")
	lead, tail := edgeSilence(voice, 24000)
	if lead != 1440 || tail != 1680 {
		t.Errorf("edge silence %d and %d, want 1440 and 1680", lead, tail)
	}
	for _, c := range []struct {
		name string
		in   []float32
		size int
		file string
	}{
		{"no pause", slices.Repeat(voice, 12), 143400, "valley_speech_tail.f32"},
		{"pause after 5 s", slices.Concat(slices.Repeat(voice, 5), make([]float32, 7200), slices.Repeat(voice, 7)), 118372, "valley_pause_tail.f32"},
	} {
		got := TrimRefAudio(c.in, 24000, 8)
		if len(got) != c.size {
			t.Errorf("%s: got %d samples, want %d", c.name, len(got), c.size)
			continue
		}
		want := readF32(t, c.file)
		split := c.size - len(want)
		wantClose(t, c.name, got[:split], c.in[1440-240:][:split], 0)
		wantClose(t, c.name+", tail", got[split:], want, 1e-7)
	}
}

// Speed.

func BenchmarkResample30s(b *testing.B) {
	// The last two need 16000 different filters.
	for _, r := range [][2]int{{24000, 16000}, {44100, 16000}, {48000, 16000}, {44100, 48000}, {44101, 16000}, {383999, 16000}} {
		b.Run(fmt.Sprintf("%dto%d", r[0], r[1]), func(b *testing.B) {
			in := sine(r[0], 30, 440, 0.5)
			for b.Loop() {
				ResampleSinc(in, r[0], r[1])
			}
		})
	}
}

func BenchmarkFbank30s(b *testing.B) {
	in := sine(16000, 30, 440, 0.5)
	for b.Loop() {
		if _, _, err := KaldiFbank80(in); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkTimeScale10s(b *testing.B) {
	in := glottal(48000, 10, 150)
	for _, speed := range []struct {
		name string
		v    float64
	}{{"0.75", 0.75}, {"1.5", 1.5}} {
		b.Run(speed.name, func(b *testing.B) {
			for b.Loop() {
				if _, err := TimeScale(in, 48000, speed.v); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
