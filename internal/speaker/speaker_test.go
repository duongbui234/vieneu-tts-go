package speaker

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"hash/crc32"
	"io/fs"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/duongbui234/vieneu-tts-go/internal/assets"
	"github.com/duongbui234/vieneu-tts-go/internal/audio"
	"github.com/duongbui234/vieneu-tts-go/internal/kernels"
)

// tinyConfig has made-up weights, which testdata/golden.py computes with the
// same formulas.
var tinyConfig = config{
	mels: 16, headChannels: 3, channels: 8, growth: 4, bottleneck: 8, camHidden: 4, segment: 7, embedding: 5,
	blocks: []block{{2, 1}, {3, 2}, {1, 2}},
}

// mix returns the first n numbers of the pseudo-random sequence called name.
func mix(name string, n int) []uint32 {
	out := make([]uint32, n)
	seed := crc32.ChecksumIEEE([]byte(name))
	for i := range out {
		x := seed + uint32(i)*2654435761
		x ^= x >> 16
		x *= 2246822507
		x ^= x >> 13
		x *= 3266489909
		out[i] = x ^ x>>16
	}
	return out
}

// fractions returns n multiples of 1/1024 in [-1, 1).
func fractions(name string, n int) []float32 {
	out := make([]float32, n)
	for i, x := range mix(name, n) {
		out[i] = (float32(x%2048) - 1024) / 1024
	}
	return out
}

// tinyWeights returns the values of a tensor of the tiny network.
func tinyWeights(name string, n int) []float32 {
	base, slope := float32(0), float32(0.5)
	switch {
	case strings.HasSuffix(name, "running_var"):
		base = 1
	case strings.HasSuffix(name, "batchnorm.weight"):
		base, slope = 1, 0.25
	}
	out := fractions(name, n)
	for i, v := range out {
		out[i] = base + float32(slope*v)
	}
	return out
}

// A minimal writer of ONNX files.

func varint(field, v uint64) []byte {
	return binary.AppendUvarint(binary.AppendUvarint(nil, field<<3), v)
}

func message(field uint64, parts ...[]byte) []byte {
	body := slices.Concat(parts...)
	return append(binary.AppendUvarint(binary.AppendUvarint(nil, field<<3|2), uint64(len(body))), body...)
}

func str(field uint64, s string) []byte { return message(field, []byte(s)) }

func f32le(v ...float32) (b []byte) {
	for _, x := range v {
		b = binary.LittleEndian.AppendUint32(b, math.Float32bits(x))
	}
	return b
}

func f32s(b []byte) []float32 {
	out := make([]float32, len(b)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return out
}

func tensorProto(name string, data []float32, dims ...int) []byte {
	var b []byte
	for _, d := range dims {
		b = append(b, varint(1, uint64(d))...)
	}
	return slices.Concat(b, varint(2, 1), str(8, name), message(9, f32le(data...)))
}

func modelProto(graph ...[]byte) []byte {
	return slices.Concat(varint(1, 7), str(2, "pytorch"), message(7, graph...), message(8, varint(2, 14)))
}

// onnxFile is an ONNX file that tests can damage before they write it.
type onnxFile struct {
	tensors []*onnxTensor
	nodes   []*onnxNode
}

type onnxTensor struct {
	name string // as in the file
	key  string // for the formula of its values
	dims []int
	data []float32
}

type onnxNode struct {
	op       string
	inputs   []string
	output   string
	constant *onnxTensor
}

func (f *onnxFile) bytes() []byte {
	var graph [][]byte
	for _, n := range f.nodes {
		var b []byte
		for _, in := range n.inputs {
			b = append(b, str(1, in)...)
		}
		b = slices.Concat(b, str(2, n.output), str(3, "a name"), str(4, n.op))
		if c := n.constant; c != nil {
			b = append(b, message(5, str(1, "value"), message(5, tensorProto("", c.data, c.dims...)), varint(20, 4))...)
		}
		graph = append(graph, message(1, b))
	}
	for _, t := range f.tensors {
		graph = append(graph, message(5, tensorProto(t.name, t.data, t.dims...)))
	}
	return modelProto(graph...)
}

func (f *onnxFile) tensor(name string) *onnxTensor {
	for _, t := range f.tensors {
		if t.name == name {
			return t
		}
	}
	panic("no tensor " + name)
}

func (f *onnxFile) node(output string) *onnxNode {
	for _, n := range f.nodes {
		if n.output == output {
			return n
		}
	}
	panic("no node " + output)
}

// madeUpFile makes a file with the names of the real one. They are written out
// from a dump of its graph, independently of the loader.
func madeUpFile(c config, values func(key string, n int) []float32) *onnxFile {
	f := &onnxFile{}
	newTensor := func(name, key string, dims ...int) *onnxTensor {
		n := 1
		for _, d := range dims {
			n *= d
		}
		return &onnxTensor{name, key, dims, values(key, n)}
	}
	add := func(name, key string, dims ...int) string {
		f.tensors = append(f.tensors, newTensor(name, key, dims...))
		return name
	}
	previous := "input"
	op := func(op, output string, inputs ...string) {
		f.nodes = append(f.nodes, &onnxNode{op: op, inputs: append([]string{previous}, inputs...), output: output})
		previous = output
	}
	next := 4423 // the number of the next tensor whose layer was folded with a BatchNorm
	folded := func(path string, dims ...int) {
		w := add(fmt.Sprintf("onnx::Conv_%d", next), path+".weight", dims...)
		b := add(fmt.Sprintf("onnx::Conv_%d", next+1), path+".bias", dims[0])
		next += 3
		op("Conv", path+"/Conv_output_0", w, b)
	}
	plain := func(path string, bias bool, dims ...int) {
		name := strings.ReplaceAll(path[1:], "/", ".")
		in := []string{add(name+".weight", path+".weight", dims...)}
		if bias {
			in = append(in, add(name+".bias", path+".bias", dims[0]))
		}
		op("Conv", path+"/Conv_output_0", in...)
	}
	batchNorm := func(path string, n int) {
		name := strings.ReplaceAll(path[1:], "/", ".")
		var in []string
		for _, s := range []string{".weight", ".bias", ".running_mean", ".running_var"} {
			in = append(in, add(name+s, path+s, n))
		}
		op("BatchNormalization", path+"/BatchNormalization_output_0", in...)
	}

	h := c.headChannels
	folded("/head/conv1", h, 1, 3, 3)
	for _, layer := range []string{"layer1", "layer2"} {
		p := "/head/" + layer + "/" + layer
		folded(p+".0/conv1", h, h, 3, 3)
		folded(p+".0/conv2", h, h, 3, 3)
		folded(p+".0/shortcut/shortcut.0", h, h, 1, 1)
		folded(p+".1/conv1", h, h, 3, 3)
		folded(p+".1/conv2", h, h, 3, 3)
	}
	folded("/head/conv2", h, h, 3, 3)
	folded("/xvector/tdnn/linear", c.channels, h*c.mels/8, 5)
	n := c.channels
	for b, blk := range c.blocks {
		for l := range blk.layers {
			p := fmt.Sprintf("/xvector/block%d/tdnnd%d", b+1, l+1)
			batchNorm(p+"/nonlinear1/batchnorm", n)
			folded(p+"/linear1", c.bottleneck, n, 1)
			plain(p+"/cam_layer/linear_local", false, c.growth, c.bottleneck, 3)
			plain(p+"/cam_layer/linear1", true, c.camHidden, c.bottleneck, 1)
			plain(p+"/cam_layer/linear2", true, c.growth, c.camHidden, 1)
			n += c.growth
		}
		p := fmt.Sprintf("/xvector/transit%d", b+1)
		batchNorm(p+"/nonlinear/batchnorm", n)
		if b < len(c.blocks)-1 {
			plain(p+"/linear", false, n/2, n, 1)
		} else {
			folded(p+"/linear", n/2, n, 1)
		}
		n /= 2
	}
	plain("/xvector/dense/linear", false, c.embedding, 2*n, 1)
	const last = "/xvector/dense/nonlinear/batchnorm"
	var in []string
	for i, s := range []string{".weight", ".bias"} {
		out := last + []string{"/Constant_output_0", "/Constant_1_output_0"}[i]
		f.nodes = append(f.nodes, &onnxNode{op: "Constant", output: out, constant: newTensor(out, last+s, c.embedding)})
		in = append(in, out)
	}
	for _, s := range []string{".running_mean", ".running_var"} {
		in = append(in, add("xvector.dense.nonlinear.batchnorm"+s, last+s, c.embedding))
	}
	op("BatchNormalization", "output", in...)
	return f
}

func tinyFile() *onnxFile { return madeUpFile(tinyConfig, tinyWeights) }

func newPool(t testing.TB, threads int) *kernels.Pool {
	p := kernels.NewPool(threads)
	t.Cleanup(p.Close)
	return p
}

func tinyEncoder(t testing.TB, pool *kernels.Pool) *Encoder {
	t.Helper()
	e, err := load(tinyFile().bytes(), tinyConfig, pool)
	if err != nil {
		t.Fatal(err)
	}
	return e
}

// realFile is a file of the real size with random weights that keep the values
// in the network near 1.
var realFile = sync.OnceValue(func() *onnxFile {
	rng := rand.New(rand.NewPCG(1, 2))
	noise := make([]float32, 1<<16)
	for i := range noise {
		noise[i] = float32(rng.NormFloat64()) / 14
	}
	return madeUpFile(realConfig, func(key string, n int) []float32 {
		if strings.HasSuffix(key, "running_var") || strings.HasSuffix(key, "batchnorm.weight") {
			return slices.Repeat([]float32{1.5}, n)
		}
		var out []float32
		for len(out) < n { // each part from another place, as that is faster than more noise
			from := rng.IntN(len(noise) / 2)
			out = append(out, noise[from:][:min(1000, n-len(out))]...)
		}
		return out
	})
})

func wantClose(t *testing.T, what string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Errorf("%s: %d values, want %d", what, len(got), len(want))
		return
	}
	for i := range got {
		if d := math.Abs(float64(got[i]) - float64(want[i])); !(d <= tol) {
			t.Errorf("%s: value %d is %v, want %v", what, i, got[i], want[i])
		}
	}
}

// speech makes a voice-like sound: harmonics of a moving pitch in syllables.
func speech(sampleRate int, seconds float64) []float32 {
	out := make([]float32, int(seconds*float64(sampleRate)))
	phase := 0.0
	for i := range out {
		t := float64(i) / float64(sampleRate)
		phase += 2 * math.Pi * (140 + 30*math.Sin(3*t)) / float64(sampleRate)
		var v float64
		for h := 1.0; h <= 20; h++ {
			formant := 600 + 300*math.Sin(5*t)
			v += math.Sin(h*phase) / (1 + math.Pow((h*140-formant)/300, 2))
		}
		out[i] = float32(0.1 * v * (1.1 + math.Sin(25*t)) / 2)
	}
	return out
}

func TestParseONNXInitializersSynthetic(t *testing.T) {
	rows := []float32{1.5, -2, 3, 4, 5, 1e-30}
	packed := message(4, f32le(rows...))
	var single, dims []byte
	for _, v := range rows {
		single = append(single, append(binary.AppendUvarint(nil, 4<<3|5), f32le(v)...)...)
	}
	dims = message(1, []byte{2, 3})
	got, err := parseONNXInitializers(modelProto(
		message(5, tensorProto("raw", []float32{1, 2, 0.25}, 3, 1)),
		str(2, "torch_jit"),
		message(5, varint(1, 2), varint(1, 3), varint(2, 1), packed, str(8, "packed floats")),
		message(5, str(8, "single floats"), single, varint(2, 1), dims),
		message(5, tensorProto("scalar", []float32{7})),
		message(5, varint(2, 1), str(8, "no quantization, in parts"), str(12, "a comment"), message(4, f32le(rows[:4]...)), dims, message(4, f32le(rows[4:]...)), varint(14, 0)),
	))
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]tensor{
		"raw":                       {[]int{3, 1}, []float32{1, 2, 0.25}},
		"packed floats":             {[]int{2, 3}, rows},
		"single floats":             {[]int{2, 3}, rows},
		"no quantization, in parts": {[]int{2, 3}, rows},
		"scalar":                    {nil, []float32{7}},
	}
	if len(got) != len(want) {
		t.Errorf("%d tensors, want %d", len(got), len(want))
	}
	for name, w := range want {
		if g := got[name]; !slices.Equal(g.dims, w.dims) || !slices.Equal(g.data, w.data) {
			t.Errorf("%s: got %v, want %v", name, g, w)
		}
	}
}

func TestParseErrors(t *testing.T) {
	tensor := func(parts ...[]byte) []byte { return modelProto(message(5, parts...)) }
	float, two := varint(2, 1), varint(1, 2)
	name, data := str(8, "weights"), message(9, f32le(1, 2))
	tag := func(field, wire uint64) []byte { return binary.AppendUvarint(nil, field<<3|wire) }
	for what, c := range map[string]struct {
		file []byte
		want string
	}{
		"empty":                 {nil, "no graph"},
		"two graphs":            {slices.Concat(modelProto(), modelProto()), "more than one graph"},
		"graph as a number":     {varint(7, 1), "wire type"},
		"tensor as a number":    {modelProto(varint(5, 1)), "wire type"},
		"name as a number":      {tensor(varint(8, 1)), "wire type"},
		"dims as fixed32":       {tensor(tag(1, 5), f32le(1)), "wire type"},
		"type as bytes":         {tensor(str(2, "1")), "wire type"},
		"group":                 {slices.Concat(tag(9, 3), tag(9, 4)), "wire type 3"},
		"field 0":               {varint(0, 1), "field number"},
		"length beyond the end": {append(tag(2, 2), 200, 1, 'x'), "unexpected end"},
		"huge length":           {append(tag(2, 2), 255, 255, 255, 255, 255, 255, 255, 255, 255, 1), "unexpected end"},
		"varint too long":       {append(tag(1, 0), 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 1), "varint"},
		"varint cut off":        {append(tag(1, 0), 255), "unexpected end"},
		"fixed64 cut off":       {append(tag(1, 1), 1, 2, 3), "unexpected end"},
		"fixed32 cut off":       {append(tag(1, 5), 1, 2, 3), "unexpected end"},
		"bad dims":              {tensor(float, name, message(1, []byte{2, 200}), data), "unexpected end"},
		"negative dimension":    {tensor(float, name, varint(1, math.MaxUint64-1), data), "dimension -2"},
		"33-bit dimension":      {tensor(float, name, varint(1, 1<<32+2), data), "dimension 4294967298"},
		"no elements":           {tensor(float, name, varint(1, 0), message(9)), "[0]"},
		"overflow":              {tensor(float, name, varint(1, 1<<31-1), varint(1, 1<<31-1), varint(1, 1<<31-1), data), "invalid shape"},
		"many dimensions":       {tensor(float, name, message(1, slices.Repeat([]byte{1}, 9)), data), "dimensions"},
		"more data":             {tensor(float, name, varint(1, 1), data), "8 bytes"},
		"less data":             {tensor(float, name, varint(1, 3), data), "8 bytes"},
		"more floats":           {tensor(float, name, varint(1, 1), message(4, f32le(1, 2))), "8 bytes"},
		"no data":               {tensor(float, name, two), "0 bytes"},
		"half a float":          {tensor(float, name, two, message(4, []byte{1, 2, 3})), "3 bytes"},
		"both kinds of data":    {tensor(float, name, two, data, message(4, f32le(1, 2))), "float_data"},
		"int64":                 {tensor(varint(2, 7), name, two, data), "type 7"},
		"no type":               {tensor(name, two, data), "type 0"},
		"external data":         {tensor(float, name, two, varint(14, 1)), "external"},
		"duplicate":             {modelProto(message(5, float, name, two, data), message(5, float, name, two, data)), "duplicate"},
		"NaN":                   {modelProto(message(5, tensorProto("weights", []float32{0, float32(math.NaN())}, 2))), "NaN"},
		"infinity":              {modelProto(message(5, tensorProto("weights", []float32{float32(math.Inf(-1))}, 1))), "-Inf"},
	} {
		got, err := parseONNXInitializers(c.file)
		if err == nil || got != nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %d tensors, error %v, want one about %q", what, len(got), err, c.want)
		}
	}
}

// TestDamagedFiles cuts and changes a file everywhere. Damage to a weight can go
// unnoticed, but nothing may panic or take much memory.
func TestDamagedFiles(t *testing.T) {
	whole := tinyFile().bytes()
	try := func(raw []byte) error {
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		e, err := load(raw, tinyConfig, nil)
		runtime.ReadMemStats(&after)
		if got := after.TotalAlloc - before.TotalAlloc; got > 1<<20 {
			t.Fatalf("%d bytes allocated for a file of %d", got, len(raw))
		}
		if (e == nil) != (err != nil) {
			t.Fatalf("encoder %v with error %v", e != nil, err)
		}
		return err
	}
	if err := try(whole); err != nil {
		t.Fatal(err)
	}
	const tail = 2 + 2 // the last field is the version of the operators
	for n := 0; n < len(whole)-tail-2; n += 7 {
		if try(whole[:n]) == nil {
			t.Errorf("no error for the first %d of %d bytes", n, len(whole))
		}
	}
	rng := rand.New(rand.NewPCG(3, 4))
	for range 5000 {
		raw := slices.Clone(whole)
		for range 1 + rng.IntN(3) {
			raw[rng.IntN(len(raw))] ^= 1 << rng.IntN(8)
		}
		try(raw)
	}
}

func TestLoadErrors(t *testing.T) {
	const (
		shortcut = "/head/layer2/layer2.0/shortcut/shortcut.0/Conv_output_0"
		tdnn     = "/xvector/tdnn/linear/Conv_output_0"
		norm     = "/xvector/block2/tdnnd3/nonlinear1/batchnorm/BatchNormalization_output_0"
		constant = "/xvector/dense/nonlinear/batchnorm/Constant_output_0"
	)
	remove := func(output string) func(*onnxFile) {
		return func(f *onnxFile) {
			f.nodes = slices.DeleteFunc(f.nodes, func(n *onnxNode) bool { return n.output == output })
		}
	}
	for what, c := range map[string]struct {
		change func(*onnxFile)
		want   string
	}{
		"no nodes":          {func(f *onnxFile) { f.nodes = nil }, "/head/conv1/Conv_output_0"},
		"missing node":      {remove(shortcut), shortcut},
		"missing layer":     {remove(norm), norm},
		"another operator":  {func(f *onnxFile) { f.node(tdnn).op = "MatMul" }, tdnn},
		"missing tensor":    {func(f *onnxFile) { f.node(tdnn).inputs[1] = "gone" }, `"gone"`},
		"no weight":         {func(f *onnxFile) { f.node(tdnn).inputs = f.node(tdnn).inputs[:1] }, tdnn},
		"few statistics":    {func(f *onnxFile) { f.node(norm).inputs = f.node(norm).inputs[:4] }, norm},
		"missing constant":  {remove(constant), constant},
		"not a constant":    {func(f *onnxFile) { f.node(constant).op = "Shape" }, constant},
		"no constant value": {func(f *onnxFile) { f.node(constant).constant = nil }, constant},
		"bad constant":      {func(f *onnxFile) { f.node(constant).constant.data[1] = float32(math.NaN()) }, constant},
		"long constant":     {func(f *onnxFile) { f.node(constant).constant.dims = []int{5, 1} }, constant},
		"wrong shape":       {func(f *onnxFile) { f.tensor("xvector.dense.linear.weight").dims = []int{5, 14} }, "xvector.dense.linear.weight"},
		"turned around":     {func(f *onnxFile) { f.tensor("xvector.transit2.linear.weight").dims = []int{20, 10, 1} }, "xvector.transit2.linear.weight"},
		"wrong bias":        {func(f *onnxFile) { f.tensor("onnx::Conv_4424").dims = []int{3, 1} }, "onnx::Conv_4424"},
		"negative variance": {func(f *onnxFile) { f.tensor("xvector.transit1.nonlinear.batchnorm.running_var").data[2] = -1 }, "xvector.transit1.nonlinear.batchnorm.running_var"},
		"two nodes":         {func(f *onnxFile) { f.nodes = append(f.nodes, f.node(tdnn)) }, tdnn},
	} {
		f := tinyFile()
		c.change(f)
		e, err := load(f.bytes(), tinyConfig, nil)
		if err == nil || e != nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: encoder %v, error %v, want one about %q", what, e != nil, err, c.want)
		}
	}

	path := filepath.Join(t.TempDir(), "encoder.onnx")
	if _, err := LoadONNX(path, nil); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("no file: error %v", err)
	}
	if err := os.WriteFile(path, tinyFile().bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadONNX(path, nil); err == nil || !strings.Contains(err.Error(), path) || !strings.Contains(err.Error(), "onnx::Conv_4423") {
		t.Errorf("a tiny network: error %v, want one about the shape of its first tensor and %s", err, path)
	}
}

// TestCAMPPForwardShapeAndParity compares the tiny network with golden.py, for
// an even and an odd number of frames and any number of threads.
func TestCAMPPForwardShapeAndParity(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("testdata", "golden.json"))
	if err != nil {
		t.Fatal(err)
	}
	var golden map[string][]float32
	if err := json.Unmarshal(raw, &golden); err != nil {
		t.Fatal(err)
	}
	if len(golden) != 2 {
		t.Fatalf("%d golden embeddings", len(golden))
	}
	for key, want := range golden {
		frames, _ := strconv.Atoi(key)
		feats := fractions("feats", frames*tinyConfig.mels)
		for i := range feats {
			feats[i] *= 4
		}
		given := slices.Clone(feats)
		var first []float32
		for _, threads := range []int{0, 1, 2, 5} {
			var pool *kernels.Pool
			if threads > 0 {
				pool = newPool(t, threads)
			}
			got, err := tinyEncoder(t, pool).embed(feats, frames)
			if err != nil {
				t.Fatal(err)
			}
			wantClose(t, key+" frames", got, want, 2e-6)
			if first == nil {
				first = got
			}
			if !slices.Equal(got, first) {
				t.Errorf("%s frames, %d threads: got %v, want %v", key, threads, got, first)
			}
		}
		if !slices.Equal(feats, given) {
			t.Error("embed changes the features")
		}
	}
}

// wideConfig is tinyConfig with the features of Extract.
var wideConfig = func() config {
	c := tinyConfig
	c.mels = 80
	return c
}()

func wideEncoder(t testing.TB, pool *kernels.Pool) *Encoder {
	t.Helper()
	e, err := load(madeUpFile(wideConfig, tinyWeights).bytes(), wideConfig, pool)
	if err != nil {
		t.Fatal(err)
	}
	return e
}

func extract(t testing.TB, e *Encoder, samples []float32, rate int) []float32 {
	t.Helper()
	got, err := e.Extract(samples, rate)
	if err != nil {
		t.Fatal(err)
	}
	return got
}

func TestExtract(t *testing.T) {
	e := wideEncoder(t, newPool(t, 2))
	clip := speech(16000, 1.5)
	given := slices.Clone(clip)
	want := extract(t, e, clip, 16000)
	if len(want) != wideConfig.embedding {
		t.Fatalf("%d values", len(want))
	}
	if again := extract(t, e, clip, 16000); !slices.Equal(again, want) || &again[0] == &want[0] {
		t.Error("the same clip gives another embedding or the same slice")
	}
	if !slices.Equal(clip, given) {
		t.Error("Extract changes its input")
	}

	// It is the network on the features of the trimmed clip at 16 kHz.
	frames, feats, err := audio.KaldiFbank80(audio.TrimSilence(clip, 16000))
	if err != nil {
		t.Fatal(err)
	}
	if got, err := e.embed(feats, frames); err != nil || !slices.Equal(got, want) {
		t.Errorf("embed gives %v, error %v, want %v", got, err, want)
	}

	// Silence beyond the 10 ms that TrimSilence keeps changes nothing.
	quiet := make([]float32, 16000*3)
	padded := func(n int) []float32 { return slices.Concat(quiet[:n], clip, quiet[:n]) }
	if got, want := extract(t, e, padded(len(quiet)), 16000), extract(t, e, padded(160), 16000); !slices.Equal(got, want) {
		t.Errorf("with silence around it: got %v, want %v", got, want)
	}
	for _, rate := range []int{8000, 24000, 44100, 48000, 384000} {
		extract(t, e, speech(rate, 0.5), rate)
	}
}

// TestExtractLimit checks that the silence goes before the cut at 30 s.
func TestExtractLimit(t *testing.T) {
	e := wideEncoder(t, newPool(t, 0))
	const rate = 8000
	clip := audio.TrimSilence(slices.Concat(make([]float32, 5*rate), speech(rate, 31)), rate)
	want := extract(t, e, clip[:30*rate], rate)
	if got := extract(t, e, slices.Concat(make([]float32, 5*rate), clip), rate); !slices.Equal(got, want) {
		t.Errorf("got %v, want %v", got, want)
	}
	if got := extract(t, e, clip[:30*rate-80], rate); slices.Equal(got, want) {
		t.Error("the last 10 ms make no difference")
	}
}

func TestExtractErrors(t *testing.T) {
	e := wideEncoder(t, nil)
	with := func(v float64) []float32 {
		x := speech(16000, 0.2)
		x[100] = float32(v)
		return x
	}
	loud := func(n int) []float32 { return slices.Repeat([]float32{0.5, -0.5}, n/2) }
	for what, c := range map[string]struct {
		samples []float32
		rate    int
		want    string
	}{
		"no samples":   {nil, 16000, "empty or silent"},
		"silence":      {make([]float32, 48000), 48000, "empty or silent"},
		"noise floor":  {slices.Repeat([]float32{0.001, -0.001}, 8000), 16000, "empty or silent"},
		"NaN":          {with(math.NaN()), 16000, "sample 100 is NaN"},
		"infinity":     {with(math.Inf(1)), 16000, "sample 100 is +Inf"},
		"no rate":      {loud(1600), 0, "sample rate 0"},
		"low rate":     {loud(1600), 7999, "sample rate 7999"},
		"high rate":    {loud(1600), 384001, "sample rate 384001"},
		"negative":     {loud(1600), -16000, "sample rate -16000"},
		"one window":   {loud(160), 16000, "10 ms of sound, need at least 45 ms"},
		"short":        {loud(718), 16000, "need at least 45 ms"},
		"short 48 kHz": {loud(2100), 48000, "need at least 45 ms"},
	} {
		got, err := e.Extract(c.samples, c.rate)
		if err == nil || got != nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v, error %v, want one about %q", what, got, err, c.want)
		}
		little := strings.Contains(c.want, "silent") || strings.Contains(c.want, "45 ms")
		if errors.Is(err, ErrTooLittleSound) != little {
			t.Errorf("%s: %v is ErrTooLittleSound: %v", what, err, !little)
		}
	}
	extract(t, e, loud(720), 16000)
	if _, err := e.embed(make([]float32, 2*80), 2); err == nil {
		t.Error("no error for 2 frames")
	}

	// Weights that are finite but far too large, as in a damaged file.
	f := madeUpFile(wideConfig, tinyWeights)
	for i := range f.tensor("xvector.transit1.linear.weight").data {
		f.tensor("xvector.transit1.linear.weight").data[i] = 3e38
	}
	e, err := load(f.bytes(), wideConfig, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got, err := e.Extract(speech(16000, 0.5), 16000); err == nil || got != nil || !strings.Contains(err.Error(), "the embedding has the value") {
		t.Errorf("huge weights: %v, error %v", got, err)
	}
}

func TestConcurrentExtract(t *testing.T) {
	e := wideEncoder(t, newPool(t, 3))
	var wg sync.WaitGroup
	for i := range 4 {
		clip := speech(16000, 0.3+0.2*float64(i))
		want := extract(t, e, clip, 16000)
		for range 2 {
			wg.Go(func() {
				for range 5 {
					if got, err := e.Extract(clip, 16000); err != nil || !slices.Equal(got, want) {
						t.Errorf("clip %d: a concurrent Extract gives %v, error %v, want %v", i, got, err, want)
					}
				}
			})
		}
	}
	wg.Wait()
}

// TestRealConfig has the numbers of the real graph. The loader cannot check the
// dilations and the segment, because the weights have the same shapes without
// them. The strides are in the code, for TestCAMPPForwardShapeAndParity.
func TestRealConfig(t *testing.T) {
	want := config{
		mels:         80,
		headChannels: 32,
		channels:     128,
		growth:       32,
		bottleneck:   128,
		camHidden:    64,
		segment:      100, // kernel and stride of AveragePool
		embedding:    192,
		// Layers in xvector/block1 to block3, and the dilation of linear_local.
		blocks: []block{{12, 1}, {24, 2}, {16, 2}},
	}
	if !reflect.DeepEqual(realConfig, want) {
		t.Errorf("realConfig is %+v, want %+v", realConfig, want)
	}
}

// TestRealNamesAndSizes loads a file that has the names and shapes of the real
// one with other values.
func TestRealNamesAndSizes(t *testing.T) {
	f := realFile()
	values := 0
	for _, x := range f.tensors {
		values += len(x.data)
	}
	// As in the real file.
	if len(f.tensors) != 617 || 4*values != 27_630_720 {
		t.Fatalf("%d tensors with %d bytes", len(f.tensors), 4*values)
	}
	path := filepath.Join(t.TempDir(), "speaker_encoder.onnx")
	if err := os.WriteFile(path, f.bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
	e, err := LoadONNX(path, newPool(t, 4))
	if err != nil {
		t.Fatal(err)
	}
	if !raceEnabled() {
		wantBasics(t, e, speech(24000, 1), 24000)
	}
}

// raceEnabled reports whether the race detector is on. It makes a network of the
// real size some 100 times slower.
func raceEnabled() bool {
	info, _ := debug.ReadBuildInfo()
	return info != nil && slices.Contains(info.Settings, debug.BuildSetting{Key: "-race", Value: "true"})
}

// wantBasics checks what holds for any weights.
func wantBasics(t *testing.T, e *Encoder, clip []float32, rate int) {
	t.Helper()
	want := extract(t, e, clip, rate)
	if len(want) != 192 {
		t.Fatalf("%d values", len(want))
	}
	if got := extract(t, e, clip, rate); !slices.Equal(got, want) {
		t.Error("the second run differs")
	}
	single := *e
	single.pool = nil
	if got := extract(t, &single, clip, rate); !slices.Equal(got, want) {
		t.Errorf("without a pool the result differs from that on %d threads", e.pool.Threads())
	}
}

// Real model.

const needModel = "no real model: set VIENEU_TEST_SPEAKER_ONNX, or put it at .scratch/vieneu-app/engine/speaker_encoder.onnx or in the cache with `vieneu download`"

// realPath returns the path of the real model, or "".
func realPath() string {
	if path := os.Getenv("VIENEU_TEST_SPEAKER_ONNX"); path != "" {
		return path
	}
	for _, path := range []string{
		filepath.Join("..", "..", ".scratch", "vieneu-app", "engine", "speaker_encoder.onnx"),
		filepath.Join(assets.DefaultHome(), "speaker_encoder.onnx"),
	} {
		if _, err := os.Stat(path); err == nil {
			return path
		}
	}
	return ""
}

func realEncoder(t testing.TB, pool *kernels.Pool) *Encoder {
	t.Helper()
	path := realPath()
	if path == "" {
		t.Skip(needModel)
	}
	if raceEnabled() {
		t.Skip("too slow with the race detector")
	}
	t.Logf("model: %s", path)
	e, err := LoadONNX(path, pool)
	if err != nil {
		t.Fatal(err)
	}
	return e
}

// referenceClips returns the WAV files of the reference, or none without one.
func referenceClips(t testing.TB) []string {
	t.Helper()
	dir := os.Getenv("VIENEU_TEST_SPEAKER_REF")
	if dir == "" {
		return nil
	}
	clips, err := filepath.Glob(filepath.Join(dir, "*.wav"))
	if err != nil || len(clips) == 0 {
		t.Fatalf("VIENEU_TEST_SPEAKER_REF: %d WAV files in %s, error %v", len(clips), dir, err)
	}
	return clips
}

func readWAV(t testing.TB, path string) ([]float32, int) {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	samples, rate, err := audio.ReadWAV(f)
	if err != nil {
		t.Fatalf("%s: %v", path, err)
	}
	return samples, rate
}

// compare returns the cosine and the largest difference.
func compare(t *testing.T, got, want []float32) (cosine, maxErr float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%d values, want %d", len(got), len(want))
	}
	var gg, ww, gw float64
	for i := range want {
		g, w := float64(got[i]), float64(want[i])
		gg += float64(g * g)
		ww += float64(w * w)
		gw += float64(g * w)
		maxErr = max(maxErr, math.Abs(g-w))
	}
	return gw / math.Sqrt(gg*ww), maxErr
}

// TestRealModelParity compares with what the official package computes for each
// NAME.wav of the reference: NAME.feat.f32 has the features of the whole clip,
// NAME.net.f32 the network's result for them, and NAME.emb.f32 the embedding of
// the clip after TrimSilence, which the official package leaves to its callers.
func TestRealModelParity(t *testing.T) {
	e := realEncoder(t, newPool(t, 0))
	clips := referenceClips(t)
	if clips == nil {
		t.Skip("no reference: set VIENEU_TEST_SPEAKER_REF to a directory with clips and the official results for them")
	}
	for _, path := range clips {
		base := strings.TrimSuffix(path, ".wav")
		name := filepath.Base(base)
		read := func(suffix string) []float32 {
			raw, err := os.ReadFile(base + suffix)
			if err != nil {
				t.Fatal(err)
			}
			return f32s(raw)
		}
		samples, rate := readWAV(t, path)
		feats := read(".feat.f32")
		frames := len(feats) / e.cfg.mels
		t.Logf("PARITY %s: %.2f s at %d Hz, T=%d", name, float64(len(samples))/float64(rate), rate, frames)
		report := func(what string, got, want []float32, atLeast float64) {
			cosine, maxErr := compare(t, got, want)
			t.Logf("PARITY %s: %s: cosine %.10f, max abs error %.3g", name, what, cosine, maxErr)
			if !(cosine >= atLeast) {
				t.Errorf("%s: %s: cosine %v, want %v", name, what, cosine, atLeast)
			}
		}
		got, err := e.embed(feats, frames)
		if err != nil {
			t.Fatal(err)
		}
		report("network", got, read(".net.f32"), 0.9999)
		report("extract", extract(t, e, samples, rate), read(".emb.f32"), 0.9999)

		// The official features are those of the clip as it is, up to 30 s.
		samples = samples[:min(len(samples), maxSeconds*rate)]
		n, own, err := audio.KaldiFbank80(audio.ResampleSinc(samples, rate, sampleRate))
		if err != nil {
			t.Fatal(err)
		}
		if n != frames {
			t.Logf("PARITY %s: fbank: %d frames of ours", name, n)
			continue
		}
		report("fbank", own, feats, 0)
	}
}

func TestRealModelBasics(t *testing.T) {
	e := realEncoder(t, newPool(t, 4))
	samples, rate := speech(24000, 3), 24000
	if clips := referenceClips(t); clips != nil {
		samples, rate = readWAV(t, clips[0])
	}
	wantBasics(t, e, samples, rate)

	at24 := extract(t, e, audio.ResampleSinc(samples, rate, 24000), 24000)
	at48 := extract(t, e, audio.ResampleSinc(samples, rate, 48000), 48000)
	cosine, _ := compare(t, at48, at24)
	t.Logf("PARITY 24 kHz and 48 kHz: cosine %.8f", cosine)
	if !(cosine > 0.99) {
		t.Errorf("the same clip at 24 and 48 kHz has a cosine of %v", cosine)
	}
}

// benchFile returns the real file, or one of its size.
var benchFile = sync.OnceValues(func() ([]byte, error) {
	if path := realPath(); path != "" {
		return os.ReadFile(path)
	}
	return realFile().bytes(), nil
})

func BenchmarkExtract(b *testing.B) {
	raw, err := benchFile()
	if err != nil {
		b.Fatal(err)
	}
	for _, seconds := range []int{3, 8, 30} {
		clip := speech(48000, float64(seconds))
		for _, threads := range []int{1, 4, 8} {
			b.Run(fmt.Sprintf("%ds/threads=%d", seconds, threads), func(b *testing.B) {
				e, err := load(raw, realConfig, newPool(b, threads))
				if err != nil {
					b.Fatal(err)
				}
				b.ReportAllocs()
				for b.Loop() {
					extract(b, e, clip, 48000)
				}
			})
		}
	}
}

// BenchmarkLoadONNX also reports the memory that an encoder holds.
func BenchmarkLoadONNX(b *testing.B) {
	raw, err := benchFile()
	if err != nil {
		b.Fatal(err)
	}
	path := filepath.Join(b.TempDir(), "speaker_encoder.onnx")
	if err := os.WriteFile(path, raw, 0o600); err != nil {
		b.Fatal(err)
	}
	heap := func() float64 {
		runtime.GC()
		var m runtime.MemStats
		runtime.ReadMemStats(&m)
		return float64(m.HeapAlloc) / (1 << 20)
	}
	before := heap()
	b.ReportAllocs()
	var e *Encoder
	for b.Loop() {
		if e, err = LoadONNX(path, nil); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportMetric(heap()-before, "MiB-held")
	runtime.KeepAlive(e)
}
