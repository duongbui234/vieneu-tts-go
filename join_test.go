package vieneu

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/duongbui234/vieneu-tts-go/internal/audio"
)

const ms = sampleRate / 1000

// tone is a sound of n samples, which begins and ends abruptly.
func tone(n int) []float32 {
	x := make([]float32, n)
	for i := range x {
		x[i] = 0.5 * float32(math.Cos(float64(i)*2*math.Pi*220/sampleRate))
	}
	return x
}

// hush is near silence of n samples, which is not digital silence.
func hush(n int) []float32 {
	x := make([]float32, n)
	for i := range x {
		x[i] = 0.001 * float32(1-2*(i%2))
	}
	return x
}

type chunkAudio struct {
	before  gap
	samples []float32
}

// joinAll puts chunks together, dividing them into parts of the length that size returns.
func joinAll(j *joiner, chunks []chunkAudio, size func() int) []float32 {
	var out []float32
	for _, c := range chunks {
		j.begin(c.before)
		for rest := c.samples; len(rest) > 0; {
			n := min(size(), len(rest))
			out = append(out, j.push(rest[:n])...)
			rest = rest[n:]
		}
		out = append(out, j.end()...)
	}
	return append(out, j.finish()...)
}

func whole() int { return math.MaxInt }

// silences returns the lengths in ms of the silence at the start, of each pause inside
// and at the end, in windows of 10 ms.
func silences(x []float32) []int {
	out := []int{0}
	quiet := true
	for i := 0; i+silenceWindow <= len(x); i += silenceWindow {
		var sum float64
		for _, v := range x[i:][:silenceWindow] {
			sum += math.Abs(float64(v))
		}
		if now := sum/silenceWindow < 0.0056; now != quiet {
			quiet = now
			if quiet {
				out = append(out, 0)
			}
		}
		if quiet {
			out[len(out)-1] += 10
		}
	}
	if !quiet {
		out = append(out, 0)
	}
	return out
}

func near(got, want []int) bool {
	return slices.EqualFunc(got, want, func(a, b int) bool { return a-b <= 20 && b-a <= 20 })
}

func TestPausesBetweenChunks(t *testing.T) {
	sound := tone(200 * ms)
	for name, c := range map[string]struct {
		chunks []chunkAudio
		want   []int // at the start, inside, at the end
	}{
		"no silence of their own": {
			[]chunkAudio{{0, sound}, {betweenParagraphs, sound}, {betweenSentences, sound}, {insideSentence, sound}, {atPauseMark, sound}},
			[]int{0, 700, 500, 300, 1400, 0},
		},
		"some silence": {
			[]chunkAudio{
				{0, slices.Concat(sound, hush(120*ms))},
				{betweenParagraphs, slices.Concat(hush(200*ms), sound, hush(50*ms))},
				{insideSentence, slices.Concat(hush(20*ms), sound, hush(80*ms))},
			},
			[]int{0, 700, 300, 80},
		},
		"more silence than wanted": {
			[]chunkAudio{{0, slices.Concat(sound, hush(400*ms))}, {betweenSentences, slices.Concat(hush(600*ms), sound)}},
			[]int{0, 1000, 0},
		},
		"a silent chunk between two": {
			[]chunkAudio{{0, sound}, {betweenSentences, hush(100 * ms)}, {betweenSentences, sound}},
			[]int{0, 500, 0},
		},
		"a tiny chunk": {
			[]chunkAudio{{0, sound}, {betweenSentences, hush(ms)}, {betweenSentences, sound}},
			[]int{0, 500, 0},
		},
	} {
		got := joinAll(newJoiner(false, 1), c.chunks, whole)
		if s := silences(got); !near(s, c.want) {
			t.Errorf("%s: silences of %v ms, want %v", name, s, c.want)
		}
		// Nothing of the chunks is cut.
		total, pauses := 0, 0
		for _, p := range c.chunks {
			total += len(p.samples)
		}
		for _, s := range c.want[1 : len(c.want)-1] {
			pauses += s * ms
		}
		if len(got) < total || len(got) > total+pauses {
			t.Errorf("%s: %d samples from %d", name, len(got), total)
		}
	}
}

func TestJoinsDoNotClick(t *testing.T) {
	loud := tone(100 * ms)
	// No zeros are needed before this one, whose tone starts at 0.
	quiet := slices.Concat(hush(700*ms), loud[55:])
	for _, next := range [][]float32{loud, quiet} {
		x := joinAll(newJoiner(false, 1), []chunkAudio{{0, loud}, {insideSentence, next}}, whole)
		for i := 1; i < len(x); i++ {
			if step := math.Abs(float64(x[i] - x[i-1])); step > 0.02 { // the tone has steps of 0.0144
				t.Fatalf("a step of %.3f after %d ms", step, i/ms)
			}
		}
	}
}

func TestLeadingSilenceIsTrimmed(t *testing.T) {
	rest := slices.Concat(tone(200*ms), hush(300*ms))
	soft := tone(30 * ms) // a consonant below the level that counts as sound
	for i := range soft {
		soft[i] *= 0.01
	}
	speech := slices.Concat(hush(580*ms), soft, rest)
	stream := func() int { return 320 * ms } // four frames
	for name, j := range map[string]*joiner{"offline": newJoiner(false, 1), "stream": newJoiner(true, 1)} {
		got := joinAll(j, []chunkAudio{{0, speech}}, stream)
		if want := speech[(580+30-50)*ms:]; !slices.Equal(got, want) {
			t.Errorf("%s: %d ms are left of %d, want %d", name, len(got)/ms, len(speech)/ms, len(want)/ms)
		}
	}

	// Sound from the start stays as it is.
	if got := joinAll(newJoiner(false, 1), []chunkAudio{{0, rest}}, stream); !slices.Equal(got, rest) {
		t.Error("speech without silence at the start was changed")
	}
	// Silence over two chunks is trimmed as one.
	got := joinAll(newJoiner(false, 1), []chunkAudio{{0, hush(200 * ms)}, {betweenParagraphs, slices.Concat(hush(100*ms), rest)}}, whole)
	if s := silences(got); !near(s, []int{50, 300}) {
		t.Errorf("silences of %v ms after a silent first chunk", s)
	}

	// At any speed, the silence of the model counts as it came from the model.
	for _, speed := range []float64{0.5, 1, 2} {
		var got [2][]float32
		for i, j := range []*joiner{newJoiner(false, speed), newJoiner(true, speed)} {
			scaler, err := audio.NewStreamTimeScaler(sampleRate, speed)
			if err != nil {
				t.Fatal(err)
			}
			j.begin(0)
			for part := range slices.Chunk(slices.Concat(hush(750*ms), rest), stream()) {
				got[i] = append(got[i], j.push(scaler.Push(part))...)
			}
			got[i] = append(got[i], j.push(scaler.Flush())...)
			got[i] = slices.Concat(got[i], j.end(), j.finish())
		}
		if s := silences(got[0]); !near(s[:1], []int{50}) {
			t.Errorf("speed %v: %d ms of silence at the start, want 50", speed, s[0])
		}
		if !slices.Equal(got[1], got[0]) {
			t.Errorf("speed %v: silences of %v ms in a stream, %v as a whole", speed, silences(got[1]), silences(got[0]))
		}
	}

	// A stream does not wait forever, and then leaves nothing out.
	j := newJoiner(true, 1)
	j.begin(0)
	held := 0
	var out []float32
	for range 30 {
		held += 100 * ms
		out = append(out, j.push(hush(100*ms))...)
		if len(out) == 0 && held >= maxStreamLead {
			t.Fatalf("nothing after %d ms of silence", held/ms)
		}
	}
	out = append(append(out, j.end()...), j.finish()...)
	if len(out) != held {
		t.Errorf("%d samples of %d", len(out), held)
	}
	// Nor is short silence lost.
	if got := joinAll(newJoiner(true, 1), []chunkAudio{{0, hush(100 * ms)}}, whole); len(got) != 100*ms {
		t.Errorf("%d samples of silence, want all", len(got))
	}
}

// TestJoinerIgnoresDivision checks that a stream has the audio of the whole.
func TestJoinerIgnoresDivision(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	for range 300 {
		var chunks []chunkAudio
		for range 1 + r.IntN(4) {
			c := chunkAudio{before: gap(r.IntN(4))}
			for range r.IntN(4) {
				part := hush(r.IntN(900 * ms))
				switch r.IntN(4) {
				case 0, 1:
					part = tone(r.IntN(300 * ms))
				case 2: // shorter than a window
					part = part[:min(len(part), r.IntN(silenceWindow))]
				}
				c.samples = append(c.samples, part...)
			}
			chunks = append(chunks, c)
		}
		stream, speed := r.IntN(2) == 0, 0.5+1.5*r.Float64()
		want := joinAll(newJoiner(stream, speed), chunks, whole)
		longest := []int{silenceWindow / 2, 400 * ms}[r.IntN(2)]
		got := joinAll(newJoiner(stream, speed), chunks, func() int { return 1 + r.IntN(longest) })
		if !slices.Equal(got, want) {
			t.Fatalf("%d samples in parts, %d as a whole", len(got), len(want))
		}
	}

	// The pause is complete in the middle of the window in which the sound begins.
	chunks := []chunkAudio{{0, slices.Concat(tone(200*ms), hush(5*ms))}, {insideSentence, slices.Concat(hush(291*ms), tone(200*ms))}}
	want := joinAll(newJoiner(false, 1), chunks, whole)
	got := joinAll(newJoiner(false, 1), chunks, func() int { return ms })
	if !slices.Equal(got, want) {
		t.Errorf("around such a pause, %d samples in parts, %d as a whole", len(got), len(want))
	}
}

// TestJoinerSlicesAreSeparate checks that the receiver may change what it got.
func TestJoinerSlicesAreSeparate(t *testing.T) {
	chunks := []chunkAudio{{0, tone(300 * ms)}, {insideSentence, tone(300 * ms)}}
	want := joinAll(newJoiner(true, 1), chunks, whole)
	j := newJoiner(true, 1)
	var got []float32
	take := func(x []float32) {
		got = append(got, x...)
		for i := range x[:cap(x)] {
			x[:cap(x)][i] = 9
		}
	}
	for _, c := range chunks {
		j.begin(c.before)
		for part := range slices.Chunk(slices.Clone(c.samples), 1000) {
			take(j.push(part))
		}
		take(j.end())
	}
	take(j.finish())
	if !slices.Equal(got, want) {
		t.Error("changing a piece changed the next ones")
	}
}
