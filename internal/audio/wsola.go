package audio

import (
	"fmt"
	"math"
	"slices"
)

// Ported to Go from wsola.rs in VieNeu-TTS-Rust (Apache-2.0): TD-PICOLA time
// scaling as in libsonic. The read position only moves forward. Voiced speech
// is stretched or shortened by whole pitch periods, and consonants are copied
// where possible.

// TimeScale changes the tempo of samples without changing the pitch: at speed
// 2 the result is half as long. speed must be in [0.5, 2]; within 0.001 of 1
// the result is an exact copy. It never aliases samples.
func TimeScale(samples []float32, sampleRate int, speed float64) ([]float32, error) {
	s, err := NewStreamTimeScaler(sampleRate, speed)
	if err != nil {
		return nil, err
	}
	if !s.active {
		return slices.Clone(samples), nil
	}
	s.buf = samples // process only reads it
	out := s.process()
	return append(out, samples[s.pos:]...), nil
}

// StreamTimeScaler is TimeScale for audio that arrives in chunks. However the
// input is split, the output is the same as TimeScale's. It is not safe for
// concurrent use. It comes from NewStreamTimeScaler; the zero value only copies
// its input.
type StreamTimeScaler struct {
	active bool // if false, as at a speed close to 1, Push copies

	speed, invSpeed float64

	// In samples.
	minPeriod, maxPeriod int // 2.5 to 15 ms: pitch of 400 to 67 Hz
	window               int // 10 ms, also the period used in silence
	lookahead            int // what one step may read: two periods
	maxDebt              float64
	maxTransientCredit   float64
	forceCredit          float64

	buf []float32
	pos int // start of what is not yet processed in buf
	// owed is how many samples the output is behind the requested length. It
	// is negative if the output is ahead.
	owed float64

	// Scratch space of analyze.
	energy []float64 // prefix sums of squares from pos on
	coarse []float64 // correlation at every third lag
}

// NewStreamTimeScaler returns a scaler for speed in [0.5, 2].
func NewStreamTimeScaler(sampleRate int, speed float64) (*StreamTimeScaler, error) {
	if !(speed >= 0.5 && speed <= 2) {
		return nil, fmt.Errorf("audio: speed %v is outside 0.5 to 2", speed)
	}
	if err := CheckSampleRate(sampleRate); err != nil {
		return nil, fmt.Errorf("audio: time scale: %w", err)
	}
	if speed >= 0.999 && speed <= 1.001 {
		return new(StreamTimeScaler), nil
	}
	// The reference takes a float32. At speeds such as 0.8 the rounding
	// decides where the first period goes.
	speed = float64(float32(speed))
	s := &StreamTimeScaler{
		active:             true,
		speed:              speed,
		invSpeed:           1 / speed,
		minPeriod:          sampleRate * 25 / 10000,
		maxPeriod:          sampleRate * 150 / 10000,
		window:             sampleRate / 100,
		maxDebt:            0.050 * float64(sampleRate),
		maxTransientCredit: 0.035 * float64(sampleRate),
		forceCredit:        0.025 * float64(sampleRate),
	}
	s.lookahead = 2 * s.maxPeriod
	s.energy = make([]float64, s.lookahead+1)
	s.coarse = make([]float64, (s.maxPeriod-s.minPeriod)/coarseStep+1)
	return s, nil
}

// Push adds input and returns the output that is ready, which may be none. It
// keeps up to 30 ms back. The result is a new slice, and chunk is not retained.
func (s *StreamTimeScaler) Push(chunk []float32) []float32 {
	if !s.active {
		return slices.Clone(chunk)
	}
	if s.pos >= 4096 { // not on every call, which would be slow for tiny chunks
		s.buf = s.buf[:copy(s.buf, s.buf[s.pos:])]
		s.pos = 0
	}
	s.buf = append(s.buf, chunk...)
	return s.process()
}

// Flush returns the rest of the output and resets s for a new stream.
func (s *StreamTimeScaler) Flush() []float32 {
	out := slices.Clone(s.buf[s.pos:])
	s.buf, s.pos, s.owed = s.buf[:0], 0, 0
	return out
}

// process handles all input that has enough lookahead.
func (s *StreamTimeScaler) process() []float32 {
	rest := len(s.buf) - s.pos
	if rest < s.lookahead {
		return nil
	}
	// Room for everything owed, plus the most that the output gets ahead.
	room := float64(rest)*s.invSpeed + max(s.owed, 0) + s.maxDebt
	out := make([]float32, 0, int(room))
	for s.pos+s.lookahead <= len(s.buf) {
		// Analyze only once at least half the shortest period is due.
		if math.Abs(s.owed) < 0.5*float64(s.minPeriod) || (s.owed > 0) != (s.speed < 1) {
			out = s.copyStep(out)
			continue
		}
		f := s.analyze()
		due := math.Abs(s.owed) >= 0.5*float64(f.period)
		switch {
		case due && s.speed < 1 && (f.silent || f.periodic()):
			out = s.insertPeriod(out, f.period)
		case due && s.speed > 1 && (f.silent || s.mayDrop(f)):
			out = s.dropPeriod(out, f.period)
		default:
			out = s.copyStep(out)
			// Long consonants must not make the next vowel drag.
			s.owed = min(s.owed, s.maxDebt)
		}
	}
	return out
}

func (s *StreamTimeScaler) copyStep(out []float32) []float32 {
	out = append(out, s.buf[s.pos:s.pos+s.minPeriod]...)
	s.pos += s.minPeriod
	s.owed += float64(float64(s.minPeriod) * (s.invSpeed - 1))
	return out
}

// insertPeriod plays periods A and B as A, a blend back from B to A, and B. At
// low speed with much owed it stops after the blend, which doubles A. Every
// joint connects samples that are neighbours in the input.
func (s *StreamTimeScaler) insertPeriod(out []float32, p int) []float32 {
	a, b := s.buf[s.pos:][:p], s.buf[s.pos+p:][:p]
	n := float64(p)
	double := s.speed < 0.66 && s.owed >= 1.35*n
	out = append(out, a...)
	out = appendBlend(out, b, a)
	if double {
		s.pos += p
		s.owed += float64(n*s.invSpeed) - 2*n
		return out
	}
	s.pos += 2 * p
	s.owed += float64(2*n*s.invSpeed) - 3*n
	return append(out, b...)
}

// dropPeriod plays two periods as one that blends from the first to the second.
func (s *StreamTimeScaler) dropPeriod(out []float32, p int) []float32 {
	out = appendBlend(out, s.buf[s.pos:][:p], s.buf[s.pos+p:][:p])
	s.pos += 2 * p
	s.owed += float64(2*float64(p)*s.invSpeed) - float64(p)
	return out
}

// appendBlend appends a raised-cosine crossfade from x to y.
func appendBlend(out, x, y []float32) []float32 {
	for i, v := range y {
		w := fadeIn(i, len(y))
		out = append(out, float32((1-w)*x[i])+float32(w*v))
	}
	return out
}

// fadeIn is the gain at sample i of a raised-cosine fade over n samples.
func fadeIn(i, n int) float32 {
	return float32(0.5 - 0.5*math.Cos((float64(i)+0.5)*(math.Pi/float64(n))))
}

// frameInfo describes the input at the read position.
type frameInfo struct {
	silent    bool
	period    int
	ncc       float64 // normalized cross-correlation at period
	transient bool    // a plosive, an onset or an offset
	stable    bool    // the next two periods are about equally loud
}

func (f frameInfo) periodic() bool {
	return !f.transient && f.ncc >= 0.68 && f.stable
}

// mayDrop reports whether a period of f may go. Consonants are kept until the
// output is too far behind the requested speed.
func (s *StreamTimeScaler) mayDrop(f frameInfo) bool {
	if f.transient && s.owed > -s.maxTransientCredit {
		return false
	}
	return f.ncc >= 0.55 || s.owed <= -s.forceCredit
}

// coarseStep is the lag step of the first correlation scan.
const coarseStep = 3

// analyze finds the pitch period at the read position.
func (s *StreamTimeScaler) analyze() frameInfo {
	x := s.buf[s.pos:][:s.lookahead]
	ref := x[:s.window]
	energy := s.energy
	for i, v := range ref {
		energy[i+1] = energy[i] + square(v)
	}
	refEnergy := energy[s.window]
	if math.Sqrt(refEnergy/float64(s.window)) < 0.005 {
		return frameInfo{silent: true, period: s.window}
	}
	for i := s.window; i < len(x); i++ {
		energy[i+1] = energy[i] + square(x[i])
	}
	// between returns the energy of x[from:to].
	between := func(from, to int) float64 { return max(energy[to]-energy[from], 1e-12) }
	ncc := func(dot float64, lag int) float64 {
		return dot / (math.Sqrt(refEnergy*between(lag, lag+s.window)) + 1e-9)
	}

	// Coarse scan with every third lag and every second sample.
	top := 0
	for i := range s.coarse {
		lag := s.minPeriod + i*coarseStep
		shifted := x[lag:][:len(ref)]
		var dot float32
		for j := 0; j < len(ref); j += 2 {
			dot += float32(ref[j] * shifted[j])
		}
		s.coarse[i] = ncc(2*float64(dot), lag)
		if s.coarse[i] > s.coarse[top] {
			top = i
		}
	}
	// Take the first peak near the maximum, not a multiple of the period.
	if best := s.coarse[top]; best >= 0.60 {
		top = slices.IndexFunc(s.coarse, func(r float64) bool { return r >= 0.90*best })
		for top+1 < len(s.coarse) && s.coarse[top+1] >= s.coarse[top] {
			top++
		}
	}

	// Refine around it with every lag and every sample.
	center := s.minPeriod + top*coarseStep
	f := frameInfo{period: center, ncc: math.Inf(-1)}
	for lag := max(center-3, s.minPeriod); lag <= min(center+3, s.maxPeriod); lag++ {
		shifted := x[lag:][:len(ref)]
		var dot float32
		for j, v := range ref {
			dot += float32(v * shifted[j])
		}
		if r := ncc(float64(dot), lag); r > f.ncc {
			f.period, f.ncc = lag, r
		}
	}
	ratio := between(f.period, 2*f.period) / between(0, f.period)
	f.stable = ratio >= 0.40 && ratio <= 2.50

	// Compare two neighbouring spans of about 5 ms.
	half := 2 * s.minPeriod
	e0, e1 := energy[half], energy[2*half]-energy[half]
	f.transient = e1 > float64(3.2*e0)+1e-6 || e0 > float64(3.2*e1)+1e-6
	return f
}

// CrossfadeAppend appends next to dst so that they overlap by fadeSamples, or
// by the shorter of the two if that is less, with raised-cosine gains that sum
// to 1. Without an overlap it is a plain append. It overwrites the end of dst
// and, like append, may return dst's array, so the caller must use the result
// in place of dst. next is not changed or retained.
func CrossfadeAppend(dst, next []float32, fadeSamples int) []float32 {
	n := max(0, min(fadeSamples, len(dst), len(next)))
	tail := dst[len(dst)-n:]
	for i, v := range next[:n] {
		// In this form equal samples stay exactly as they are.
		tail[i] += float32(fadeIn(i, n) * (v - tail[i]))
	}
	return append(dst, next[n:]...)
}
