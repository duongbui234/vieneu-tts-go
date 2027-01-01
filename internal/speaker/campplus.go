// Package speaker is the CAM++ speaker encoder of 3D-Speaker (see NOTICE): it
// turns a clip of speech into the 192 numbers that describe its voice. It reads
// the weights from the ONNX file that the TTS model comes with.
package speaker

import (
	"errors"
	"fmt"
	"math"
	"os"
	"slices"

	"github.com/duongbui234/vieneu-tts-go/internal/audio"
	"github.com/duongbui234/vieneu-tts-go/internal/kernels"
)

const (
	sampleRate = 16_000 // of the audio that the network's features come from
	maxSeconds = 30
	// minFrames gives two frames after the network's stride, which is what a
	// standard deviation needs. minSamples is the audio for them.
	minFrames  = 3
	minSamples = 400 + (minFrames-1)*160

	normEps = 1e-5
)

// ErrTooLittleSound is in the errors about a clip that is silent or too short.
var ErrTooLittleSound = errors.New("too little sound")

// config has the sizes of a network. Only tests use another one than realConfig.
type config struct {
	mels         int // a multiple of 8
	headChannels int
	channels     int // at the start of the first block
	growth       int // channels that a layer adds
	bottleneck   int // channels inside a layer
	camHidden    int // channels inside its mask
	segment      int // frames that share a mask
	embedding    int
	blocks       []block
}

// block is a number of layers, whose output is halved in channels.
type block struct{ layers, dilation int }

var realConfig = config{
	mels: 80, headChannels: 32, channels: 128, growth: 32, bottleneck: 128, camHidden: 64, segment: 100, embedding: 192,
	blocks: []block{{12, 1}, {24, 2}, {16, 2}},
}

// Encoder computes speaker embeddings. It does not change after LoadONNX, so any
// number of goroutines can use it.
type Encoder struct {
	cfg  config
	pool *kernels.Pool

	headIn, headOut conv
	residuals       []residual

	tdnn   conv
	blocks []denseBlock

	dense     conv
	denseNorm batchNorm
}

// conv is a convolution with kernels of size values in each dimension.
type conv struct {
	w, bias       []float32 // bias can be nil
	in, out, size int
}

type batchNorm struct{ weight, bias, mean, variance []float32 }

// residual computes relu(conv2(relu(conv1(x))) + shortcut(x)).
type residual struct {
	conv1, conv2 conv
	shortcut     *conv // nil for x itself
}

type denseBlock struct {
	layers   []denseLayer
	dilation int
	norm     batchNorm
	transit  conv
}

// denseLayer adds channels to x. They are the local convolution of
// h = relu(linear(relu(norm(x)))), multiplied by a mask that comes from the
// means of h over the clip and over a segment.
type denseLayer struct {
	norm         batchNorm
	linear       conv
	local        conv
	mask1, mask2 conv
}

// LoadONNX reads the encoder from speaker_encoder.onnx. The encoder computes on
// pool, which can be nil and must stay open.
func LoadONNX(path string, pool *kernels.Pool) (*Encoder, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("speaker: %w", err)
	}
	e, err := load(raw, realConfig, pool)
	if err != nil {
		return nil, fmt.Errorf("speaker: %s: %w", path, err)
	}
	return e, nil
}

func load(raw []byte, cfg config, pool *kernels.Pool) (*Encoder, error) {
	l := &loader{}
	if l.tensors, l.err = parseONNXInitializers(raw); l.err != nil {
		return nil, l.err
	}
	if l.nodes, l.err = parseONNXNodes(raw); l.err != nil {
		return nil, l.err
	}
	h := cfg.headChannels
	e := &Encoder{cfg: cfg, pool: pool, headIn: l.conv2D("/head/conv1", h, 1, 3)}
	for _, name := range []string{"/head/layer1/layer1.0", "/head/layer1/layer1.1", "/head/layer2/layer2.0", "/head/layer2/layer2.1"} {
		r := residual{conv1: l.conv2D(name+"/conv1", h, h, 3), conv2: l.conv2D(name+"/conv2", h, h, 3)}
		if name[len(name)-1] == '0' {
			c := l.conv2D(name+"/shortcut/shortcut.0", h, h, 1)
			r.shortcut = &c
		}
		e.residuals = append(e.residuals, r)
	}
	e.headOut = l.conv2D("/head/conv2", h, h, 3)

	n := cfg.channels
	e.tdnn = l.conv1D("/xvector/tdnn/linear", n, h*cfg.mels/8, 5)
	for i, b := range cfg.blocks {
		d := denseBlock{dilation: b.dilation}
		for j := range b.layers {
			name := fmt.Sprintf("/xvector/block%d/tdnnd%d", i+1, j+1)
			d.layers = append(d.layers, denseLayer{
				norm:   l.batchNorm(name+"/nonlinear1/batchnorm/BatchNormalization_output_0", n),
				linear: l.conv1D(name+"/linear1", cfg.bottleneck, n, 1),
				local:  l.conv1D(name+"/cam_layer/linear_local", cfg.growth, cfg.bottleneck, 3),
				mask1:  l.conv1D(name+"/cam_layer/linear1", cfg.camHidden, cfg.bottleneck, 1),
				mask2:  l.conv1D(name+"/cam_layer/linear2", cfg.growth, cfg.camHidden, 1),
			})
			n += cfg.growth
		}
		name := fmt.Sprintf("/xvector/transit%d", i+1)
		d.norm = l.batchNorm(name+"/nonlinear/batchnorm/BatchNormalization_output_0", n)
		d.transit = l.conv1D(name+"/linear", n/2, n, 1)
		n /= 2
		e.blocks = append(e.blocks, d)
	}
	e.dense = l.conv1D("/xvector/dense/linear", cfg.embedding, 2*n, 1)
	e.denseNorm = l.batchNorm("output", cfg.embedding)
	if l.err != nil {
		return nil, l.err
	}
	return e, nil
}

// loader finds weights through the node that uses them, because the export
// renamed those of each layer that it merged with a BatchNorm. It works until
// the first error, after which it returns nothing.
type loader struct {
	tensors map[string]tensor
	nodes   map[string]node
	err     error
}

func (l *loader) conv1D(name string, out, in, size int) conv {
	return l.conv(name, conv{in: in, out: out, size: size}, out, in, size)
}

func (l *loader) conv2D(name string, out, in, size int) conv {
	return l.conv(name, conv{in: in, out: out, size: size}, out, in, size, size)
}

func (l *loader) conv(name string, c conv, shape ...int) conv {
	in := l.inputs("Conv", name+"/Conv_output_0", 2)
	if l.err != nil {
		return c
	}
	c.w = l.tensor(in[1], shape...)
	if len(in) > 2 {
		c.bias = l.tensor(in[2], c.out)
	}
	return c
}

func (l *loader) batchNorm(output string, channels int) batchNorm {
	in := l.inputs("BatchNormalization", output, 5)
	if l.err != nil {
		return batchNorm{}
	}
	b := batchNorm{l.tensor(in[1], channels), l.tensor(in[2], channels), l.tensor(in[3], channels), l.tensor(in[4], channels)}
	for i, v := range b.variance {
		if v < 0 && l.err == nil {
			l.err = fmt.Errorf("tensor %q has the variance %v at index %d", in[4], v, i)
		}
	}
	return b
}

// inputs returns the names of at least n inputs of the node with that output.
func (l *loader) inputs(op, output string, n int) []string {
	if l.err != nil {
		return nil
	}
	if node := l.nodes[output]; node.op == op && len(node.inputs) >= n {
		return node.inputs
	}
	l.err = fmt.Errorf("no %s with %d inputs computes %q", op, n, output)
	return nil
}

// tensor returns an initializer or the value of a Constant.
func (l *loader) tensor(name string, shape ...int) []float32 {
	if l.err != nil {
		return nil
	}
	t, ok := l.tensors[name]
	if !ok {
		n := l.nodes[name]
		if n.op != "Constant" || n.value == nil {
			l.err = fmt.Errorf("the file has no tensor %q", name)
			return nil
		}
		if _, t, l.err = parseTensor(n.value); l.err != nil {
			l.err = fmt.Errorf("constant %q: %w", name, l.err)
			return nil
		}
	}
	if !slices.Equal(t.dims, shape) {
		l.err = fmt.Errorf("tensor %q has shape %v, want %v", name, t.dims, shape)
		return nil
	}
	return t.data
}

// Extract returns the embedding of the voice in mono audio, 192 values that are
// not normalised. It ignores silence at both ends and what follows the first
// 30 s.
func (e *Encoder) Extract(samples []float32, rate int) ([]float32, error) {
	if err := audio.CheckSampleRate(rate); err != nil {
		return nil, fmt.Errorf("speaker: %w", err)
	}
	for i, v := range samples {
		if v-v != 0 {
			return nil, fmt.Errorf("speaker: sample %d is %v", i, v)
		}
	}
	samples = audio.TrimSilence(samples, rate)
	if len(samples) == 0 {
		return nil, fmt.Errorf("speaker: %w: the audio is empty or silent", ErrTooLittleSound)
	}
	samples = samples[:min(len(samples), maxSeconds*rate)]
	wav := audio.ResampleSinc(samples, rate, sampleRate)
	if len(wav) < minSamples {
		return nil, fmt.Errorf("speaker: %w: the audio has %d ms of sound, need at least %d ms",
			ErrTooLittleSound, len(wav)*1000/sampleRate, minSamples*1000/sampleRate)
	}
	frames, feats, err := audio.KaldiFbank80(wav)
	if err != nil {
		return nil, fmt.Errorf("speaker: %w", err)
	}
	return e.embed(feats, frames)
}

// embed runs the network on features of [frames, mels].
func (e *Encoder) embed(feats []float32, frames int) ([]float32, error) {
	if frames < minFrames {
		return nil, fmt.Errorf("speaker: got %d frames, need at least %d", frames, minFrames)
	}
	x := e.xvector(e.head(feats, frames), frames)
	out := make([]float32, e.cfg.embedding)
	e.conv1D(&e.dense, x, out, 1, 1, 1)
	e.denseNorm.apply(out, 0, len(out), 1)
	for _, v := range out {
		if v-v != 0 {
			return nil, fmt.Errorf("speaker: the embedding has the value %v", v)
		}
	}
	return out, nil
}

// head is the 2D part of the network. It works on [channels, rows, frames] and
// returns [channels*rows, frames].
func (e *Encoder) head(feats []float32, frames int) []float32 {
	rows := e.cfg.mels
	in := make([]float32, rows*frames)
	for t := range frames {
		for m, v := range feats[t*rows:][:rows] {
			in[m*frames+t] = v
		}
	}
	// Only the first layer makes values for all rows.
	size := e.cfg.headChannels * rows * frames
	x, y, z := make([]float32, size), make([]float32, size/2), make([]float32, size/2)
	x = e.conv2D(&e.headIn, in, x, rows, frames, 1)
	e.relu(x)
	for i := range e.residuals {
		r := &e.residuals[i]
		stride := 1
		if r.shortcut != nil {
			stride = 2
		}
		y = e.conv2D(&r.conv1, x, y, rows, frames, stride)
		e.relu(y)
		z = e.conv2D(&r.conv2, y, z, rows/stride, frames, 1)
		shortcut := x
		if r.shortcut != nil {
			shortcut = e.conv2D(r.shortcut, x, y, rows, frames, stride)
		}
		e.split(len(z), func(lo, hi int) { kernels.Axpy(z[lo:hi], shortcut[lo:hi], 1) })
		e.relu(z)
		rows /= stride
		x, z = z, x
	}
	out := e.conv2D(&e.headOut, x, y, rows, frames, 2)
	e.relu(out)
	return out
}

// xvector is the 1D part of the network up to its statistics over time: for
// [channels, frames] it returns the mean and then the standard deviation of each
// channel that it computes.
func (e *Encoder) xvector(in []float32, frames int) []float32 {
	n := (frames-1)/2 + 1
	widest := 0
	for _, b := range e.blocks {
		widest = max(widest, len(b.norm.mean))
	}
	// A layer writes its channels behind those that x has.
	x, h := make([]float32, widest*n), make([]float32, e.cfg.bottleneck*n)
	normed := make([]float32, widest*n)
	segments := (n + e.cfg.segment - 1) / e.cfg.segment
	means := make([]float32, e.cfg.bottleneck*segments)
	hidden, mask := make([]float32, e.cfg.camHidden*segments), make([]float32, e.cfg.growth*segments)

	channels := e.cfg.channels
	e.conv1D(&e.tdnn, in, x[:channels*n], frames, 2, 1)
	e.relu(x[:channels*n])
	for i := range e.blocks {
		b := &e.blocks[i]
		for j := range b.layers {
			l := &b.layers[j]
			e.normReLU(&l.norm, x, normed, n)
			e.conv1D(&l.linear, normed[:channels*n], h, n, 1, 1)
			e.relu(h)

			// The mask is the same for all frames of a segment.
			kernels.AvgPool1D(h, e.cfg.bottleneck, n, e.cfg.segment, means)
			for c := range e.cfg.bottleneck {
				all := float32(mean(h[c*n:][:n]))
				for s := range segments {
					means[c*segments+s] += all
				}
			}
			e.conv1D(&l.mask1, means, hidden, segments, 1, 1)
			kernels.ReLUInPlace(hidden)
			e.conv1D(&l.mask2, hidden, mask, segments, 1, 1)

			added := x[channels*n:][:e.cfg.growth*n]
			e.conv1D(&l.local, h, added, n, 1, b.dilation)
			for c := range e.cfg.growth {
				row := added[c*n:][:n]
				for _, v := range mask[c*segments:][:segments] {
					part := row[:min(e.cfg.segment, len(row))]
					scale := float32(1 / (1 + math.Exp(-float64(v))))
					for t := range part {
						part[t] *= scale
					}
					row = row[len(part):]
				}
			}
			channels += e.cfg.growth
		}
		e.normReLU(&b.norm, x, normed, n)
		e.conv1D(&b.transit, normed[:channels*n], x[:b.transit.out*n], n, 1, 1)
		channels = b.transit.out
	}
	e.relu(x[:channels*n])

	stats := make([]float32, 2*channels)
	for c := range channels {
		row := x[c*n:][:n]
		m := mean(row)
		var sum float64
		for _, v := range row {
			d := float64(v) - m
			sum += float64(d * d)
		}
		stats[c], stats[channels+c] = float32(m), float32(math.Sqrt(sum/float64(n-1)))
	}
	return stats
}

// conv2D computes a convolution of [c.in, rows, frames] into buf and returns the
// part of buf that it used. The stride is that of the rows, which it divides.
func (e *Encoder) conv2D(c *conv, x, buf []float32, rows, frames, stride int) []float32 {
	out := buf[:c.out*rows/stride*frames]
	kernels.Conv2D(e.pool, x[:c.in*rows*frames], c.in, rows, frames, c.w, c.bias, c.out, c.size, c.size, stride, 1, c.size/2, c.size/2, out)
	return out
}

// conv1D computes a convolution of [c.in, frames], padded so that a stride of 1
// keeps the length.
func (e *Encoder) conv1D(c *conv, x, out []float32, frames, stride, dilation int) {
	kernels.Conv1D(e.pool, x, c.in, frames, c.w, c.bias, c.out, c.size, stride, c.size/2*dilation, dilation, 1, out)
}

// normReLU computes out = relu(b(x)) for so many frames.
func (e *Encoder) normReLU(b *batchNorm, x, out []float32, frames int) {
	e.split(len(b.mean), func(lo, hi int) {
		part := out[lo*frames : hi*frames]
		copy(part, x[lo*frames:])
		b.apply(part, lo, hi, frames)
		kernels.ReLUInPlace(part)
	})
}

// apply normalizes the channels [lo, hi), which are all that x has.
func (b *batchNorm) apply(x []float32, lo, hi, frames int) {
	kernels.BatchNorm1D(x, hi-lo, frames, b.weight[lo:hi], b.bias[lo:hi], b.mean[lo:hi], b.variance[lo:hi], normEps)
}

func (e *Encoder) relu(x []float32) {
	e.split(len(x), func(lo, hi int) { kernels.ReLUInPlace(x[lo:hi]) })
}

// split calls fn on the pool for one range for each thread, which together are
// [0, n).
func (e *Encoder) split(n int, fn func(lo, hi int)) {
	e.pool.Run(func(id, threads int) { fn(id*n/threads, (id+1)*n/threads) })
}

func mean(x []float32) float64 {
	var sum float64
	for _, v := range x {
		sum += float64(v)
	}
	return sum / float64(len(x))
}
