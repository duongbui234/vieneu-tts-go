package audio

import "math"

// Ported to Go from resample_sinc_mono in VieNeu-TTS-Rust (Apache-2.0).

const (
	sincLobes  = 90   // zero crossings of the sinc on each side
	sincCutoff = 0.9568 // of the lower Nyquist frequency
)

// ResampleSinc converts in from srcRate to dstRate with a sinc low-pass under
// a Blackman-Harris window. The result is a new slice of round(len(in) *
// dstRate / srcRate) samples, at least one. It is nil if in is empty or a rate
// is not positive.
func ResampleSinc(in []float32, srcRate, dstRate int) []float32 {
	if len(in) == 0 || srcRate <= 0 || dstRate <= 0 {
		return nil
	}
	if srcRate == dstRate {
		return append([]float32(nil), in...)
	}
	ratio := float64(dstRate) / float64(srcRate)
	out := make([]float32, int(max(1, math.Round(float64(len(in))*ratio))))
	cutoff := min(ratio, 1) * sincCutoff
	support := sincLobes / cutoff // in input samples

	// Output i lies at input position i*down/up. Its fraction repeats every up
	// outputs, so each filter is computed once and used for all of them.
	g := gcd(srcRate, dstRate)
	up, down := dstRate/g, srcRate/g
	filter := make([]float64, 0, 2*int(support)+2)
	for first := range min(up, len(out)) {
		pos := int64(first) * int64(down) // in units of 1/up
		frac := float64(pos%int64(up)) / float64(up)
		lo := int(math.Ceil(frac - support))
		hi := int(math.Floor(frac + support))
		filter = filter[:0]
		var total float64
		for k := lo; k <= hi; k++ {
			w := windowedSinc(frac-float64(k), cutoff, support)
			filter = append(filter, w)
			total += w
		}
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

func windowedSinc(x, cutoff, support float64) float64 {
	window := i0(12.5 * math.Sqrt(max(0, 1-x/support*(x/support))))
	s := math.Pi * cutoff * x
	if math.Abs(s) < 1e-9 {
		return window
	}
	return window * math.Sin(s) / s
}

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

func i0(x float64) float64 {
	t, sum := 1.0, 1.0
	for k := 1.0; t > 1e-12*sum; k++ {
		t *= x / 2 / k * (x / 2 / k)
		sum += t
	}
	return sum
}
