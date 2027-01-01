package audio

import (
	"math"
	"slices"
)

// Ported to Go from edge_silence and trim_long_reference_at_valley in
// VieNeu-TTS-Rust (Apache-2.0).

const silenceLevel float32 = 0.005623413 // -45 dBFS

// IsSilent reports whether the mean absolute value of a window of samples is at most
// -45 dBFS. Windows of 10 ms are long enough for the lowest voices.
func IsSilent(window []float32) bool {
	var sum float32
	for _, v := range window {
		sum += max(v, -v)
	}
	return !(sum/float32(len(window)) > silenceLevel)
}

// TrimSilence removes the silence at both ends of samples, except for 10 ms on
// each side. It goes by windows of 10 ms, as IsSilent sees them. The result aliases
// samples, with its capacity cut to its length, and is empty if all whole windows are
// silent.
func TrimSilence(samples []float32, sampleRate int) []float32 {
	lead, tail := edgeSilence(samples, sampleRate)
	if lead == len(samples) {
		return samples[:0:0]
	}
	margin := silenceWindow(sampleRate)
	from := max(0, lead-margin)
	to := min(len(samples), len(samples)-tail+margin)
	return samples[from:to:to]
}

func silenceWindow(sampleRate int) int {
	return max(1, sampleRate/100)
}

// edgeSilence returns how many samples are silent at the start and at the end.
// For all-silent input, lead is the whole length.
func edgeSilence(samples []float32, sampleRate int) (lead, tail int) {
	win := silenceWindow(sampleRate)
	first, end := -1, 0
	for s := 0; s+win <= len(samples); s += win {
		if !IsSilent(samples[s : s+win]) {
			if first < 0 {
				first = s
			}
			end = s + win
		}
	}
	if first < 0 {
		return len(samples), 0
	}
	return first, len(samples) - end
}

// Where TrimRefAudio looks for a pause. The upper limit is the caller's.
const (
	refMinSec   = 3.2
	refIdealSec = 5.5
)

// TrimRefAudio prepares the reference clip of a voice: it applies TrimSilence,
// and if more than maxSec seconds are left, it cuts at the quietest spot
// between 3.2 s and maxSec, slightly preferring one near 5.5 s, and fades out.
// If maxSec is 3.2 or less, it cuts at maxSec. The result is a new slice that
// never exceeds maxSec, so it is empty if maxSec is NaN or not positive.
func TrimRefAudio(samples []float32, sampleRate int, maxSec float64) []float32 {
	x := TrimSilence(samples, sampleRate)
	sr := float64(sampleRate)
	limit := math.Round(maxSec * sr)
	if !(limit >= 1) {
		return nil
	}
	if float64(len(x)) <= limit {
		return slices.Clone(x)
	}
	cut, pause := findValley(x, sr, maxSec)
	// Speech that goes on without a pause gets a longer fade and 45 ms of
	// silence, as far as the limit leaves room for it.
	fade, silence := 0.025, 0.045
	if pause {
		fade, silence = 0.015, 0
	}
	out := make([]float32, min(cut+int(math.Round(silence*sr)), int(limit)))
	copy(out, x[:cut])
	fadeOut(out[:cut], int(math.Round(fade*sr)))
	return out
}

// findValley returns where to cut x, which is longer than maxSec, and whether
// that is in a pause.
func findValley(x []float32, sr, maxSec float64) (cut int, pause bool) {
	limit := int(math.Round(maxSec * sr))
	hop := max(1, int(math.Round(0.010*sr)))
	win := max(2, int(math.Round(0.020*sr)))
	scan := min(len(x), int(math.Round((maxSec+0.25)*sr)))
	if scan <= win {
		return limit, false
	}
	rms := make([]float64, 1+(scan-win)/hop)
	for h := range rms {
		var sum float64
		for _, v := range x[h*hop:][:win] {
			sum += square(v)
		}
		rms[h] = math.Sqrt(sum / float64(win))
	}
	lo := int(math.Round(refMinSec * sr / float64(hop)))
	hi := min(int(math.Round(maxSec*sr/float64(hop))), len(rms)-1)
	if lo >= hi {
		return limit, false
	}
	sorted := slices.Sorted(slices.Values(rms[:hi+1]))
	loud := max(1e-6, sorted[len(sorted)*3/4])

	// A moving average over 180 ms ignores the 60 to 90 ms closures of
	// voiceless plosives inside words and finds the pauses between phrases.
	var best int
	var level float64
	bestScore := math.Inf(1)
	for h := lo; h <= hi; h++ {
		near := rms[max(0, h-9):min(h+9, len(rms))]
		var sum float64
		for _, v := range near {
			sum += v
		}
		avg := sum / float64(len(near))
		distance := math.Abs(float64(h*hop)/sr - refIdealSec)
		if score := avg + 0.008*loud*(distance/1.8); score < bestScore {
			best, level, bestScore = h, avg, score
		}
	}
	// The reference lets the cut pass the limit by half a window.
	cut = min(best*hop+win/2, limit)
	if level > 0.05*loud {
		return cut, false
	}
	// In a real pause, keep 55 ms after the last speech and drop the rest.
	for i := cut - 1; i >= 0; i-- {
		if math.Abs(float64(x[i])) > 0.025*loud {
			return min(cut, i+1+int(math.Round(0.055*sr))), true
		}
	}
	return cut, true
}

// fadeOut applies a raised-cosine fade to the last n samples of x.
func fadeOut(x []float32, n int) {
	n = min(n, len(x))
	for i, v := range x[len(x)-n:] {
		gain := 0.5 + 0.5*math.Cos(math.Pi*float64(i+1)/float64(n))
		x[len(x)-n+i] = v * float32(gain)
	}
}
