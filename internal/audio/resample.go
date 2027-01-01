package audio

import (
	"math"
	"sync"
)

// The filter follows soxr at its HQ setting because upstream resamples with it,
// and the speaker encoder's embedding changes with a low-pass that differs near
// 8 kHz. As fractions of the lower Nyquist frequency, all up to 0.9136 passes
// and all from 1 on is 120 dB down. The constants were fitted to the measured
// impulse response of soxr; none of its code is used.
//
// The handling of positions and ends was ported to Go from resample_sinc_mono in
// VieNeu-TTS-Rust (Apache-2.0).
const (
	sincCutoff = 0.9568 // middle of the two edges
	sincLobes  = 92     // zero crossings of the sinc on each side
	kaiserBeta = 12.5
)

// ResampleSinc converts in from srcRate to dstRate with a sinc low-pass under
// a Kaiser window. The result is a new slice of round(len(in) * dstRate /
// srcRate) samples, at least one. It is nil if in is empty or a rate is not
// positive.
func ResampleSinc(in []float32, srcRate, dstRate int) []float32 {
	if len(in) == 0 || srcRate <= 0 || dstRate <= 0 {
		return nil
	}
	if srcRate == dstRate {
		return append([]float32(nil), in...)
	}
	ratio := float64(dstRate) / float64(srcRate)
	out := make([]float32, int(max(1, math.Round(float64(len(in))*ratio))))
	design := newSincDesign(min(ratio, 1) * sincCutoff)

	// Output i lies at input position i*down/up. Its fraction repeats every up
	// outputs, so each filter is computed once and used for all of them.
	g := gcd(srcRate, dstRate)
	up, down := dstRate/g, srcRate/g
	var filter []float64
	for first := range min(up, len(out)) {
		pos := int64(first) * int64(down) // in units of 1/up
		var lo int
		var total float64
		filter, lo, total = design.filter(filter[:0], float64(pos%int64(up))/float64(up))
		start := int(pos/int64(up)) + lo - down
		for i := first; i < len(out); i += up {
			start += down
			if start >= 0 && start+len(filter) <= len(in) {
				out[i] = float32(dot64(filter, in[start:]) / total)
				continue
			}
			// Near the ends, normalise by the weights that have a sample.
			from, to := max(0, -start), min(len(filter), len(in)-start)
			var sum float64
			for _, w := range filter[from:to] {
				sum += w
			}
			if math.Abs(sum) > 1e-12 {
				out[i] = float32(dot64(filter[from:to], in[start+from:]) / sum)
			}
		}
	}
	return out
}

func gcd(a, b int) int {
	for b != 0 {
		a, b = b, a%b
	}
	return a
}

// sincDesign computes the filters of one pair of rates. There can be hundreds of
// thousands of filters with thousands of weights, so the sines and the window
// come from tables.
type sincDesign struct {
	omega   float64 // cutoff in radians per input sample
	support float64 // half the filter's width in input samples
	radius  int
	// Sine and cosine of omega*k, for k from -radius to radius.
	sin, cos []float64
	window   []float64
}

func newSincDesign(cutoff float64) *sincDesign {
	d := &sincDesign{omega: math.Pi * cutoff, support: sincLobes / cutoff, window: kaiserTable()}
	d.radius = int(d.support) + 1
	for k := -d.radius; k <= d.radius; k++ {
		sin, cos := math.Sincos(d.omega * float64(k))
		d.sin, d.cos = append(d.sin, sin), append(d.cos, cos)
	}
	return d
}

// filter appends to w the weights of the input samples lo, lo+1... for an
// output at position frac, which is in [0, 1). Their sum is total.
func (d *sincDesign) filter(w []float64, frac float64) (_ []float64, lo int, total float64) {
	lo = int(math.Ceil(frac - d.support))
	hi := int(math.Floor(frac + d.support))
	sin, cos := math.Sincos(d.omega * frac)
	for k := lo; k <= hi; k++ {
		x := frac - float64(k)
		r := x / d.support
		v := d.omega
		if x != 0 {
			// sin(omega*x), where x is frac-k.
			v = (float64(sin*d.cos[k+d.radius]) - float64(cos*d.sin[k+d.radius])) / x
		}
		// The window, between two entries of its table. The product is converted
		// too, or the compiler would fuse it into the sum.
		at := float64(r*r) * kaiserSteps
		i := int(at)
		v = float64(v * (d.window[i] + float64((at-float64(i))*(d.window[i+1]-d.window[i]))))
		w = append(w, v)
		total += v
	}
	return w, lo, total
}

const kaiserSteps = 8192

// kaiserTable returns the Kaiser window, not normalised. Entry i is for the
// distance r from the centre, as a fraction of the support, with r*r =
// i/kaiserSteps. Over r*r the window is so smooth that straight lines between the
// entries are wrong by 7e-8 of its peak at most. One more entry than needed for
// r = 1 saves a check.
var kaiserTable = sync.OnceValue(func() []float64 {
	table := make([]float64, kaiserSteps+2)
	for i := range table {
		// The power series of the Bessel function I0(beta * sqrt(1-r*r)).
		q := kaiserBeta * kaiserBeta / 4 * (1 - float64(i)/kaiserSteps)
		term := 1.0
		for n := 1.0; math.Abs(term) > 1e-12; n++ {
			table[i] += term
			term *= q / (n * n)
		}
	}
	return table
})

// dot64 returns the dot product of w and the first len(w) samples of x. Four
// sums keep the processor from waiting for each addition.
func dot64(w []float64, x []float32) float64 {
	x = x[:len(w)]
	var a, b, c, d float64
	for len(w) >= 4 && len(x) >= 4 {
		a += float64(w[0] * float64(x[0]))
		b += float64(w[1] * float64(x[1]))
		c += float64(w[2] * float64(x[2]))
		d += float64(w[3] * float64(x[3]))
		w, x = w[4:], x[4:]
	}
	for i, v := range w {
		a += float64(v * float64(x[i]))
	}
	return a + b + c + d
}

// square returns x*x, which float64 holds exactly.
func square(x float32) float64 { return float64(float64(x) * float64(x)) }
