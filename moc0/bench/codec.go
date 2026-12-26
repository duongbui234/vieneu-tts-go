package main

import (
	"encoding/json"
	"os"

	ort "github.com/yalue/onnxruntime_go"
)

// streamSpec mô tả trạng thái của bộ giải mã phát dần, đọc từ file meta của codec.
type streamSpec struct {
	Offsets []struct {
		In    string  `json:"input_name"`
		Out   string  `json:"output_name"`
		Shape []int64 `json:"shape"`
	} `json:"transformer_offsets"`
	Caches []struct {
		OffIn    string  `json:"offset_input_name"`
		OffOut   string  `json:"offset_output_name"`
		OffShape []int64 `json:"offset_shape"`
		KeyIn    string  `json:"cached_keys_input_name"`
		KeyOut   string  `json:"cached_keys_output_name"`
		ValIn    string  `json:"cached_values_input_name"`
		ValOut   string  `json:"cached_values_output_name"`
		KVShape  []int64 `json:"cache_shape"`
		PosIn    string  `json:"cached_positions_input_name"`
		PosOut   string  `json:"cached_positions_output_name"`
		PosShape []int64 `json:"positions_shape"`
	} `json:"attention_caches"`
}

func (e *engine) loadStream(path string) {
	var meta struct {
		Stream streamSpec `json:"streaming_decode"`
	}
	check(json.Unmarshal(must(os.ReadFile(path)), &meta))
	e.stream = meta.Stream
}

func filled[T ort.TensorData](v T, shape []int64) ort.Value {
	d := make([]T, ort.NewShape(shape...).FlattenedSize())
	for i := range d {
		d[i] = v
	}
	return tensor(d, shape...)
}

const decodeWindow = 25 // số frame mỗi lần giải mã, như bản Python

func (e *engine) decodeAudio(frames [][]int) []float32 {
	state := map[string]ort.Value{}
	next := map[string]string{} // tên đầu ra -> tên đầu vào lần sau
	for _, t := range e.stream.Offsets {
		state[t.In], next[t.Out] = filled[int32](0, t.Shape), t.In
	}
	for _, c := range e.stream.Caches {
		state[c.OffIn], next[c.OffOut] = filled[int32](0, c.OffShape), c.OffIn
		state[c.KeyIn], next[c.KeyOut] = filled[float32](0, c.KVShape), c.KeyIn
		state[c.ValIn], next[c.ValOut] = filled[float32](0, c.KVShape), c.ValIn
		state[c.PosIn], next[c.PosOut] = filled[int32](-1, c.PosShape), c.PosIn
	}
	var wav []float32
	for i := 0; i < len(frames); i += decodeWindow {
		win := frames[i:min(i+decodeWindow, len(frames))]
		codes := make([]int32, 0, len(win)*e.NVQ)
		for _, f := range win {
			for _, c := range f {
				codes = append(codes, int32(c))
			}
		}
		state["audio_codes"] = tensor(codes, 1, int64(len(win)), int64(e.NVQ))
		state["audio_code_lengths"] = tensor([]int32{int32(len(win))}, 1)
		out := e.codec.run(state)
		state = map[string]ort.Value{}
		var audio *ort.Tensor[float32]
		var n int
		for j, name := range e.codec.out {
			switch in, ok := next[name]; {
			case ok:
				state[in] = out[j]
			case name == "audio":
				audio = out[j].(*ort.Tensor[float32])
			case name == "audio_lengths":
				n = int(out[j].(*ort.Tensor[int32]).GetData()[0])
				check(out[j].Destroy())
			default:
				check(out[j].Destroy())
			}
		}
		shape, d := audio.GetShape(), audio.GetData()
		ch, w := int(shape[1]), int(shape[2])
		for k := range min(n, w) {
			var s float32
			for c := range ch {
				s += d[c*w+k]
			}
			wav = append(wav, s/float32(ch))
		}
		check(audio.Destroy())
	}
	for _, v := range state {
		check(v.Destroy())
	}
	return wav
}
