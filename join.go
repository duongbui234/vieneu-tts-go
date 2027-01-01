package vieneu

import (
	"math"
	"slices"
	"time"

	"github.com/duongbui234/vieneu-tts-go/internal/audio"
)

const (
	silenceWindow = sampleRate / 100      // 10 ms
	leadMargin    = 5 * silenceWindow     // silence to keep before the first sound
	maxStreamLead = sampleRate            // silence of the model that a stream holds back at the start
	joinFade      = sampleRate / 1000 * 5 // where speech meets zeros
)

// pause returns how long the silence at a border should be at least, in samples. All
// but the last are those of VieNeu-TTS 3.9.2, which measured what the model itself
// does.
func (g gap) pause() int {
	pauses := [...]time.Duration{
		insideSentence:    300 * time.Millisecond,
		betweenSentences:  500 * time.Millisecond,
		betweenParagraphs: 700 * time.Millisecond,
		atPauseMark:       2 * 700 * time.Millisecond,
	}
	return int(pauses[g] * sampleRate / time.Second)
}

// joiner makes one piece of audio from that of the chunks. Between two of them it
// fills up the silence that is there to a pause, and at the start it leaves out most of
// the silence, of which the model makes half a second. Each chunk comes in parts: begin,
// then push any number of times, then end. What the methods return is the next audio, in
// a slice of its own. How a chunk is divided makes no difference to the whole.
type joiner struct {
	maxLead int // the most silence to hold back at the start
	started bool
	tail    []float32 // the end of the audio so far, held back to be faded out

	pause   int  // wanted before this chunk
	silence int  // at the end of the audio before this chunk
	waiting bool // for a sound in this chunk, or for enough silence
	head    []float32
	sound   soundFinder
}

// newJoiner returns a joiner for speech whose speed has been changed already. The limit
// of a stream counts silence as the model made it, which takes longer to play at a low
// speed. Without a stream nobody waits, and there is no limit.
func newJoiner(stream bool, speed float64) *joiner {
	maxLead := math.MaxInt
	if stream {
		maxLead = int(maxStreamLead / speed)
	}
	return &joiner{maxLead: maxLead, waiting: true}
}

// begin starts a chunk after a border, which means nothing before the first one.
func (j *joiner) begin(border gap) {
	if !j.started {
		return // all there is so far is silence
	}
	if j.sound.found() {
		j.silence = 0
	}
	j.silence += j.sound.n - j.sound.end
	j.sound = soundFinder{}
	j.pause, j.waiting = border.pause(), true
}

func (j *joiner) push(samples []float32) []float32 {
	j.sound.push(samples)
	if !j.waiting {
		return j.pass(samples)
	}
	j.head = append(j.head, samples...)
	switch {
	case j.started:
		// The fade needs some samples, and the join the silence at the start. That is
		// counted in whole windows, as a sound may have begun in an incomplete one.
		if len(j.head) < joinFade || !j.sound.found() && j.silence+j.sound.n-len(j.sound.window) < j.pause {
			return nil
		}
		return j.join()
	case j.sound.found() && j.sound.start+silenceWindow <= j.maxLead:
		j.head = j.head[max(0, j.sound.start-leadMargin):]
	case len(j.head) < j.maxLead:
		return nil
	}
	j.started = true
	return j.release(nil)
}

// end ends a chunk.
func (j *joiner) end() []float32 {
	if !j.started || !j.waiting || len(j.head) == 0 {
		return nil
	}
	return j.join()
}

// finish returns what is left after the last chunk.
func (j *joiner) finish() []float32 { return append(j.tail, j.head...) }

// join puts head after tail, with the zeros that the pause lacks in between. Even
// without any, the fades keep a chunk that ends in the middle of a sound from clicking.
func (j *joiner) join() []float32 {
	lead := len(j.head)
	if j.sound.found() {
		lead = j.sound.start
	}
	missing := max(0, j.pause-j.silence-lead)
	j.silence += missing
	fade := min(joinFade, len(j.head))
	// The fades overlap with zeros of their own, so that the speech keeps its length.
	zeros := make([]float32, len(j.tail)+missing+fade)
	joined := audio.CrossfadeAppend(j.tail, zeros, len(j.tail))
	joined = audio.CrossfadeAppend(joined, j.head, fade)
	j.tail, j.head = nil, nil
	return j.release(joined)
}

// release returns the audio that waited.
func (j *joiner) release(joined []float32) []float32 {
	joined = append(joined, j.head...)
	j.head, j.waiting = nil, false
	return j.pass(joined)
}

// pass returns the audio so far but for a new tail.
func (j *joiner) pass(samples []float32) []float32 {
	all := append(j.tail, samples...)
	n := max(0, len(all)-joinFade)
	j.tail = slices.Clone(all[n:])
	return all[:n:n]
}

// soundFinder finds the silence at both ends of a chunk in windows of 10 ms, as
// edge_silence of VieNeu-TTS does.
type soundFinder struct {
	n          int       // samples so far
	start, end int       // of the first and the last window with sound
	window     []float32 // incomplete
}

func (f *soundFinder) found() bool { return f.end > 0 }

func (f *soundFinder) push(samples []float32) {
	f.n += len(samples)
	for len(samples) > 0 {
		k := min(silenceWindow-len(f.window), len(samples))
		f.window = append(f.window, samples[:k]...)
		samples = samples[k:]
		if len(f.window) < silenceWindow {
			return
		}
		if !audio.IsSilent(f.window) {
			if end := f.n - len(samples); f.end == 0 {
				f.start, f.end = end-silenceWindow, end
			} else {
				f.end = end
			}
		}
		f.window = f.window[:0]
	}
}
