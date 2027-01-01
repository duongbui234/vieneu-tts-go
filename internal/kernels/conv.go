package kernels

import (
	"math"
	"slices"
	"sync"
	"sync/atomic"
)

// Conv1D is PyTorch's conv1d: in is [inC, inT], w is [outC, inC/groups, kSize]
// and out is [outC, outT]. bias is nil or has outC values.
func Conv1D(p *Pool, in []float32, inC, inT int, w, bias []float32, outC, kSize, stride, pad, dilation, groups int, out []float32) {
	if groups < 1 || inC%groups != 0 || outC%groups != 0 {
		badShape("Conv1D", inC, outC, groups)
	}
	outT := convLen("Conv1D", inT, kSize, stride, pad, dilation)
	if len(in) != inC*inT || len(w) != outC*(inC/groups)*kSize || bias != nil && len(bias) != outC || len(out) != outC*outT {
		badShape("Conv1D", len(in), inC, inT, len(w), len(bias), outC, kSize, len(out))
	}
	inC, outC = inC/groups, outC/groups // of each group
	strips, rows := (outT+convStrip-1)/convStrip, inC*kSize
	eachStrip(p, groups*strips, rows, outC*rows, func(s int, buf []float32) {
		g, from := s/strips, s%strips*convStrip
		for i := range inC {
			src := in[(g*inC+i)*inT:][:inT]
			for k := range kSize {
				gather(buf[(i*kSize+k)*convStrip:][:convStrip], src, stride, from*stride+k*dilation-pad)
			}
		}
		for c := g * outC; c < (g+1)*outC; c++ {
			convolve(out[c*outT:][from:min(from+convStrip, outT)], buf, w[c*rows:][:rows], bias, c)
		}
	})
}

// Conv2D is PyTorch's conv2d without groups and dilation: in is [inC, inH, inW],
// w is [outC, inC, kH, kW] and out is [outC, outH, outW]. bias is nil or has
// outC values.
func Conv2D(p *Pool, in []float32, inC, inH, inW int, w, bias []float32, outC, kH, kW, sH, sW, pH, pW int, out []float32) {
	outH := convLen("Conv2D", inH, kH, sH, pH, 1)
	outW := convLen("Conv2D", inW, kW, sW, pW, 1)
	if len(in) != inC*inH*inW || len(w) != outC*inC*kH*kW || bias != nil && len(bias) != outC || len(out) != outC*outH*outW {
		badShape("Conv2D", len(in), inC, inH, inW, len(w), len(bias), outC, kH, kW, len(out))
	}
	strips, rows := (outW+convStrip-1)/convStrip, inC*kH*kW
	eachStrip(p, outH*strips, rows, outC*rows, func(s int, buf []float32) {
		y, from := s/strips, s%strips*convStrip
		for i := range inC {
			for ky := range kH {
				var src []float32 // stays empty for a row of the padding
				if row := y*sH + ky - pH; row >= 0 && row < inH {
					src = in[(i*inH+row)*inW:][:inW]
				}
				for kx := range kW {
					gather(buf[((i*kH+ky)*kW+kx)*convStrip:][:convStrip], src, sW, from*sW+kx-pW)
				}
			}
		}
		for c := range outC {
			convolve(out[(c*outH+y)*outW:][from:min(from+convStrip, outW)], buf, w[c*rows:][:rows], bias, c)
		}
	})
}

// convLen returns the output length of a convolution along one dimension.
func convLen(kernel string, n, kSize, stride, pad, dilation int) int {
	if kSize < 1 || stride < 1 || pad < 0 || dilation < 1 || n+2*pad < dilation*(kSize-1)+1 {
		badShape(kernel, n, kSize, stride, pad, dilation)
	}
	return (n+2*pad-dilation*(kSize-1)-1)/stride + 1
}

// The convolutions compute strips of convStrip neighbouring output values, which
// weightedSum keeps in registers, for all output channels. They first copy the
// inputs of a strip: a row for each weight of an output channel. That is cheap
// next to the work for many output channels, keeps the inputs together in the
// CPU cache and deals with padding and strides.
const convStrip = 8 * maxWidth

var convBufs = sync.Pool{New: func() any { return new([]float32) }}

// eachStrip calls fn for the strips [0, n) with a buffer of rows * convStrip
// values. It uses the pool if that is worthwhile, work being the multiply-adds
// for one position in all output channels.
func eachStrip(p *Pool, n, rows, work int, fn func(s int, buf []float32)) {
	var next atomic.Int64
	run := func(_, _ int) {
		b := convBufs.Get().(*[]float32)
		defer convBufs.Put(b)
		*b = slices.Grow((*b)[:0], rows*convStrip)[:rows*convStrip]
		for s := int(next.Add(1)) - 1; s < n; s = int(next.Add(1)) - 1 {
			fn(s, *b)
		}
	}
	if !p.worthwhile(n * convStrip * work) {
		p = nil
	}
	p.Run(run)
}

// gather copies src[i*stride+off] to dst[i], src being 0 out of range.
func gather(dst, src []float32, stride, off int) {
	lo := max(0, (stride-1-off)/stride)
	hi := min(len(dst), (len(src)-1-off+stride)/stride)
	if lo >= hi {
		clear(dst)
		return
	}
	clear(dst[:lo])
	if stride == 1 {
		copy(dst[lo:hi], src[lo+off:])
	} else {
		for i := lo; i < hi; i++ {
			dst[i] = src[i*stride+off]
		}
	}
	clear(dst[hi:])
}

// convolve computes a strip of channel c, or the part of it that out has room
// for, from the inputs in buf.
func convolve(out, buf, w, bias []float32, c int) {
	var strip [convStrip]float32
	weightedSum(strip[:], buf, w)
	if bias != nil {
		Axpy(strip[:], ones[:], bias[c])
	}
	copy(out, strip[:])
}

var ones = [convStrip]float32(slices.Repeat([]float32{1}, convStrip))

// BatchNorm1D normalizes x, which is [C, T], in place with the running mean and
// variance of each channel, as PyTorch does for inference.
func BatchNorm1D(x []float32, C, T int, weight, bias, mean, variance []float32, eps float32) {
	batchNorm("BatchNorm1D", x, C, T, weight, bias, mean, variance, eps)
}

// BatchNorm2D is BatchNorm1D for x of [C, H, W].
func BatchNorm2D(x []float32, C, H, W int, weight, bias, mean, variance []float32, eps float32) {
	batchNorm("BatchNorm2D", x, C, H*W, weight, bias, mean, variance, eps)
}

func batchNorm(kernel string, x []float32, c, n int, weight, bias, mean, variance []float32, eps float32) {
	if len(x) != c*n || len(weight) != c || len(bias) != c || len(mean) != c || len(variance) != c {
		badShape(kernel, len(x), c, n, len(weight), len(bias), len(mean), len(variance))
	}
	for i := range c {
		scale := float32(float64(weight[i]) / math.Sqrt(float64(variance[i])+float64(eps)))
		for j, v := range x[i*n:][:n] {
			x[i*n+j] = float32((v-mean[i])*scale) + bias[i]
		}
	}
}

// AvgPool1D averages each channel of x, which is [C, T], over segments of segLen
// values. The last segment can be shorter and is the mean of what it has. out is
// [C, ceil(T/segLen)].
func AvgPool1D(x []float32, C, T, segLen int, out []float32) {
	if segLen < 1 || len(x) != C*T || len(out) != C*((T+segLen-1)/segLen) {
		badShape("AvgPool1D", len(x), C, T, segLen, len(out))
	}
	for c := range C {
		for row := x[c*T:][:T]; len(row) > 0; out = out[1:] {
			seg := row[:min(segLen, len(row))]
			var sum float64
			for _, v := range seg {
				sum += float64(v)
			}
			out[0] = float32(sum / float64(len(seg)))
			row = row[len(seg):]
		}
	}
}
