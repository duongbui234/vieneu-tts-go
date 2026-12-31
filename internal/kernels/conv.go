package kernels

import "math"

// Conv1D is PyTorch's conv1d: in is [inC, inT], w is [outC, inC/groups, kSize]
// and out is [outC, outT]. bias is nil or has outC values.
func Conv1D(in []float32, inC, inT int, w, bias []float32, outC, kSize, stride, pad, dilation, groups int, out []float32) {
	if groups < 1 || inC%groups != 0 || outC%groups != 0 {
		badShape("Conv1D", inC, outC, groups)
	}
	perGroup := inC / groups
	outT := convLen("Conv1D", inT, kSize, stride, pad, dilation)
	if len(in) != inC*inT || len(w) != outC*perGroup*kSize || bias != nil && len(bias) != outC || len(out) != outC*outT {
		badShape("Conv1D", len(in), inC, inT, len(w), len(bias), outC, kSize, len(out))
	}
	for c := range outC {
		dst := out[c*outT:][:outT]
		fillBias(dst, bias, c)
		first := c / (outC / groups) * perGroup
		for i := range perGroup {
			src := in[(first+i)*inT:][:inT]
			for k, v := range w[(c*perGroup+i)*kSize:][:kSize] {
				addStrided(dst, src, v, stride, k*dilation-pad)
			}
		}
	}
}

// Conv2D is PyTorch's conv2d without groups and dilation: in is [inC, inH, inW],
// w is [outC, inC, kH, kW] and out is [outC, outH, outW]. bias is nil or has
// outC values.
func Conv2D(in []float32, inC, inH, inW int, w, bias []float32, outC, kH, kW, sH, sW, pH, pW int, out []float32) {
	outH := convLen("Conv2D", inH, kH, sH, pH, 1)
	outW := convLen("Conv2D", inW, kW, sW, pW, 1)
	if len(in) != inC*inH*inW || len(w) != outC*inC*kH*kW || bias != nil && len(bias) != outC || len(out) != outC*outH*outW {
		badShape("Conv2D", len(in), inC, inH, inW, len(w), len(bias), outC, kH, kW, len(out))
	}
	for c := range outC {
		dst := out[c*outH*outW:][:outH*outW]
		fillBias(dst, bias, c)
		for i := range inC {
			kernel := w[(c*inC+i)*kH*kW:][:kH*kW]
			for y := range outH {
				for ky := range kH {
					row := y*sH + ky - pH
					if row < 0 || row >= inH {
						continue
					}
					src := in[(i*inH+row)*inW:][:inW]
					for kx, v := range kernel[ky*kW:][:kW] {
						addStrided(dst[y*outW:][:outW], src, v, sW, kx-pW)
					}
				}
			}
		}
	}
}

// convLen returns the output length of a convolution along one dimension.
func convLen(kernel string, n, kSize, stride, pad, dilation int) int {
	if kSize < 1 || stride < 1 || pad < 0 || dilation < 1 || n+2*pad < dilation*(kSize-1)+1 {
		badShape(kernel, n, kSize, stride, pad, dilation)
	}
	return (n+2*pad-dilation*(kSize-1)-1)/stride + 1
}

func fillBias(dst, bias []float32, c int) {
	var b float32
	if bias != nil {
		b = bias[c]
	}
	for i := range dst {
		dst[i] = b
	}
}

// addStrided adds v * src[i*stride+off] to dst[i], src being 0 out of range.
func addStrided(dst, src []float32, v float32, stride, off int) {
	lo := max(0, (stride-1-off)/stride)
	hi := min(len(dst), (len(src)-1-off+stride)/stride)
	if lo >= hi {
		return
	}
	if stride == 1 {
		Axpy(dst[lo:hi], src[lo+off:hi+off], v)
		return
	}
	for i := lo; i < hi; i++ {
		dst[i] += v * src[i*stride+off]
	}
}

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
			x[i*n+j] = (v-mean[i])*scale + bias[i]
		}
	}
}
