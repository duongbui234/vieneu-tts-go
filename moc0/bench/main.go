// Chạy model VieNeu-TTS v3 Turbo thật từ Go, so token và audio với bản Python.
// Code thử của mốc 0: lỗi là dừng, chưa phải thư viện.
package main

import (
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"syscall"
	"time"

	ort "github.com/yalue/onnxruntime_go"
)

type golden struct {
	OrtLib      string `json:"ort_lib"`
	Graphs      string `json:"graphs"`
	Codec       string `json:"codec"`
	Threads     int    `json:"threads"`
	Hidden      int    `json:"hidden"`
	NVQ         int    `json:"n_vq"`
	Layers      int    `json:"layers"`
	LocalLayers int    `json:"local_layers"`
	LocalHeads  int    `json:"local_heads"`
	SGS         int    `json:"sgs"`
	EOS         int    `json:"eos"`
	AudioPad    int    `json:"audio_pad"`
	Cases       []struct {
		ID     string  `json:"id"`
		Limit  int     `json:"limit"`
		Frames [][]int `json:"frames"`
	} `json:"cases"`
}

func must[T any](v T, err error) T {
	if err != nil {
		log.Fatal(err)
	}
	return v
}

func check(err error) {
	if err != nil {
		log.Fatal(err)
	}
}

func readF32(path string) []float32 {
	b := must(os.ReadFile(path))
	v := make([]float32, len(b)/4)
	for i := range v {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return v
}

// peakMB là RAM đỉnh của tiến trình. macOS trả về byte, Linux trả về KB.
func peakMB() float64 {
	var r syscall.Rusage
	check(syscall.Getrusage(syscall.RUSAGE_SELF, &r))
	if runtime.GOOS == "darwin" {
		return float64(r.Maxrss) / 1e6
	}
	return float64(r.Maxrss) / 1e3
}

// session gọi đồ thị theo tên tensor.
type session struct {
	s       *ort.DynamicAdvancedSession
	in, out []string
}

var inORT time.Duration // tổng thời gian nằm trong ONNX Runtime

func open(path string, so *ort.SessionOptions, show bool) *session {
	in, out, err := ort.GetInputOutputInfo(path)
	check(err)
	s := &session{}
	if show {
		fmt.Printf("%s: %d vào, %d ra\n", filepath.Base(path), len(in), len(out))
	}
	for _, v := range in {
		s.in = append(s.in, v.Name)
		if show {
			fmt.Println("  vào", v.Name, v.DataType, v.Dimensions)
		}
	}
	for _, v := range out {
		s.out = append(s.out, v.Name)
		if show {
			fmt.Println("  ra ", v.Name, v.DataType, v.Dimensions)
		}
	}
	s.s = must(ort.NewDynamicAdvancedSession(path, s.in, s.out, so))
	return s
}

// run giải phóng mọi tensor đầu vào. Người gọi giải phóng đầu ra.
func (s *session) run(feed map[string]ort.Value) []ort.Value {
	in := make([]ort.Value, len(s.in))
	for i, n := range s.in {
		v, ok := feed[n]
		if !ok {
			log.Fatalf("thiếu đầu vào %q", n)
		}
		in[i] = v
	}
	out := make([]ort.Value, len(s.out))
	t := time.Now()
	check(s.s.Run(in, out))
	inORT += time.Since(t)
	for _, v := range in {
		check(v.Destroy())
	}
	return out
}

func tensor[T ort.TensorData](data []T, dims ...int64) ort.Value {
	return must(ort.NewTensor(ort.NewShape(dims...), data))
}

// take chép dữ liệu ra bộ nhớ Go rồi giải phóng tensor.
func take(v ort.Value) []float32 {
	d := slices.Clone(v.(*ort.Tensor[float32]).GetData())
	check(v.Destroy())
	return d
}

// kvFeed nhận [k0..kn, v0..vn], đúng thứ tự đầu ra của đồ thị.
func kvFeed(feed map[string]ort.Value, kv []ort.Value) map[string]ort.Value {
	n := len(kv) / 2
	for i := range n {
		feed[fmt.Sprintf("past_k_%d", i)] = kv[i]
		feed[fmt.Sprintf("past_v_%d", i)] = kv[n+i]
	}
	return feed
}

type engine struct {
	golden
	prefill, decode, acoustic, codec *session
	textEmb, audioEmb                []float32
	audioVocab                       int
	stream                           streamSpec
}

func dot(a, b []float32) float32 {
	b = b[:len(a)]
	var s0, s1, s2, s3 float32
	i := 0
	for ; i+4 <= len(a); i += 4 {
		s0 += a[i] * b[i]
		s1 += a[i+1] * b[i+1]
		s2 += a[i+2] * b[i+2]
		s3 += a[i+3] * b[i+3]
	}
	for ; i < len(a); i++ {
		s0 += a[i] * b[i]
	}
	return s0 + s1 + s2 + s3
}

func logits(x, table []float32) []float32 {
	h := len(x)
	out := make([]float32, len(table)/h)
	for i := range out {
		out[i] = dot(x, table[i*h:(i+1)*h])
	}
	return out
}

// argmax trả về thêm khoảng cách tới ứng viên thứ hai.
func argmax(v []float32) (best int, margin float32) {
	second := float32(math.Inf(-1))
	for i := 1; i < len(v); i++ {
		if v[i] > v[best] {
			second, best = v[best], i
		} else if v[i] > second {
			second = v[i]
		}
	}
	return best, v[best] - second
}

func (e *engine) audioRow(ch, code int) []float32 {
	i := (ch*e.audioVocab + code) * e.Hidden
	return e.audioEmb[i : i+e.Hidden]
}

func (e *engine) textRow(id int) []float32 {
	return e.textEmb[id*e.Hidden : (id+1)*e.Hidden]
}

const (
	penalty   = 1.2
	repWindow = 64
)

// frame sinh một frame: NVQ mã, và cờ kết thúc.
func (e *engine) frame(h []float32, prev [][]int) (codes []int, eos bool, margin float32) {
	hd := int64(e.Hidden)
	empty := make([]ort.Value, 2*e.LocalLayers)
	for i := range empty {
		empty[i] = tensor([]float32{}, 1, int64(e.LocalHeads), 0, hd/int64(e.LocalHeads))
	}
	out := e.acoustic.run(kvFeed(map[string]ort.Value{
		"token_emb":    tensor(slices.Concat(h, e.textRow(e.SGS)), 1, 2, hd),
		"position_ids": tensor([]int64{0, 1}, 1, 2),
	}, empty))
	x, kv := take(out[0]), out[1:]
	slot0, cur := x[:e.Hidden], x[e.Hidden:]
	margin = float32(math.Inf(1))
	for ch := range e.NVQ {
		if ch > 0 {
			out = e.acoustic.run(kvFeed(map[string]ort.Value{
				"token_emb":    tensor(slices.Clone(e.audioRow(ch-1, codes[ch-1])), 1, 1, hd),
				"position_ids": tensor([]int64{int64(ch + 1)}, 1, 1),
			}, kv))
			cur, kv = take(out[0]), out[1:]
		}
		l := logits(cur, e.audioEmb[ch*e.audioVocab*e.Hidden:(ch+1)*e.audioVocab*e.Hidden])
		seen := map[int]bool{}
		for _, f := range prev[max(0, len(prev)-repWindow):] {
			if c := f[ch]; !seen[c] {
				seen[c] = true
				if l[c] < 0 {
					l[c] *= penalty
				} else {
					l[c] /= penalty
				}
			}
		}
		c, m := argmax(l)
		codes, margin = append(codes, c), min(margin, m)
	}
	for _, v := range kv {
		check(v.Destroy())
	}
	t, m := argmax(logits(slot0, e.textEmb))
	return codes, t == e.EOS, min(margin, m)
}

type timing struct{ prefill, loop, codec, ort time.Duration }

func (e *engine) generate(prompt, anchor []float32, limit int) (frames [][]int, wav []float32, tm timing, margins []float32) {
	hd := int64(e.Hidden)
	n := len(prompt) / e.Hidden
	inORT = 0
	start := time.Now()
	out := e.prefill.run(map[string]ort.Value{"inputs_embeds": tensor(slices.Clone(prompt), 1, int64(n), hd)})
	h, kv := take(out[0]), out[1:]
	h = h[len(h)-e.Hidden:]
	tm.prefill = time.Since(start)

	start = time.Now()
	for t := range limit {
		codes, eos, m := e.frame(h, frames)
		frames, margins = append(frames, codes), append(margins, m)
		if eos {
			break
		}
		x := slices.Clone(e.textRow(e.SGS))
		for ch, c := range codes {
			if c == e.AudioPad {
				continue
			}
			for i, v := range e.audioRow(ch, c) {
				x[i] += v
			}
		}
		for i, v := range anchor {
			x[i] += v
		}
		out = e.decode.run(kvFeed(map[string]ort.Value{
			"inputs_embeds": tensor(x, 1, 1, hd),
			"position_ids":  tensor([]int64{int64(n + t)}, 1, 1),
		}, kv))
		h, kv = take(out[0]), out[1:]
	}
	for _, v := range kv {
		check(v.Destroy())
	}
	tm.loop = time.Since(start)

	start = time.Now()
	wav = e.decodeAudio(frames)
	tm.codec = time.Since(start)
	tm.ort = inORT
	return
}

func main() {
	dir := flag.String("golden", "out/golden", "thư mục golden.py đã ghi")
	runs := flag.Int("runs", 3, "số lần đo mỗi câu")
	flag.Parse()
	log.SetFlags(0)

	e := &engine{}
	check(json.Unmarshal(must(os.ReadFile(filepath.Join(*dir, "golden.json"))), &e.golden))
	ort.SetSharedLibraryPath(e.OrtLib)
	check(ort.InitializeEnvironment())
	so := must(ort.NewSessionOptions())
	check(so.SetIntraOpNumThreads(e.Threads))
	check(so.SetInterOpNumThreads(1))
	check(so.AddSessionConfigEntry("session.intra_op.allow_spinning", "0"))

	start := time.Now()
	e.prefill = open(filepath.Join(e.Graphs, "vieneu_prefill.onnx"), so, true)
	e.decode = open(filepath.Join(e.Graphs, "vieneu_decode_step.onnx"), so, true)
	e.acoustic = open(filepath.Join(e.Graphs, "vieneu_acoustic_cached.onnx"), so, true)
	e.codec = open(filepath.Join(e.Codec, "moss_audio_tokenizer_decode_step.onnx"), so, true)
	e.loadStream(filepath.Join(e.Codec, "codec_browser_onnx_meta.json"))
	e.textEmb = readF32(filepath.Join(*dir, "text_emb.f32"))
	e.audioEmb = readF32(filepath.Join(*dir, "audio_emb.f32"))
	e.audioVocab = len(e.audioEmb) / e.NVQ / e.Hidden
	load := time.Since(start)

	failed := false
	for _, c := range e.Cases {
		prompt := readF32(filepath.Join(*dir, c.ID+".prompt.f32"))
		anchor := readF32(filepath.Join(*dir, c.ID+".anchor.f32"))
		want := readF32(filepath.Join(*dir, c.ID+".wav.f32"))
		var frames [][]int
		var wav, margins []float32
		var all []timing
		for range *runs {
			var tm timing
			frames, wav, tm, margins = e.generate(prompt, anchor, c.Limit)
			all = append(all, tm)
		}
		med := func(f func(timing) time.Duration) float64 {
			v := make([]time.Duration, len(all))
			for i, t := range all {
				v[i] = f(t)
			}
			slices.Sort(v)
			return v[len(v)/2].Seconds()
		}
		pre, loop, codec := med(func(t timing) time.Duration { return t.prefill }), med(func(t timing) time.Duration { return t.loop }), med(func(t timing) time.Duration { return t.codec })
		total := pre + loop + codec
		fmt.Printf("%s: prefill %.0f ms, %.1f ms/frame, codec %.0f ms, RTF %.3f, ngoài ONNX Runtime %.1f ms/frame\n",
			c.ID, pre*1e3, loop*1e3/float64(len(frames)), codec*1e3, total/(float64(len(wav))/48000),
			(total-med(func(t timing) time.Duration { return t.ort }))*1e3/float64(len(frames)))

		diff := -1
		for i := range max(len(frames), len(c.Frames)) {
			if i >= len(frames) || i >= len(c.Frames) || !slices.Equal(frames[i], c.Frames[i]) {
				diff = i
				break
			}
		}
		if diff >= 0 {
			m := float32(math.NaN())
			if diff < len(margins) {
				m = margins[diff]
			}
			fmt.Printf("    TOKEN LỆCH từ frame %d (Go %d frame, Python %d), khoảng cách nhỏ nhất %g\n", diff, len(frames), len(c.Frames), m)
			failed = true
			continue
		}
		var worst float64
		for i := range min(len(wav), len(want)) {
			worst = max(worst, math.Abs(float64(wav[i]-want[i])))
		}
		fmt.Printf("    %d frame giống hệt Python, khoảng cách nhỏ nhất %g; audio %d mẫu (Python %d), lệch tối đa %g\n",
			len(frames), slices.Min(margins), len(wav), len(want), worst)
	}
	fmt.Printf("onnxruntime %s, %d luồng, mở engine %.2f s, RAM đỉnh %.0f MB\n", ort.GetVersion(), e.Threads, load.Seconds(), peakMB())
	if failed {
		os.Exit(1)
	}
}
