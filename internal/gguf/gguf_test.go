package gguf

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
)

var le = binary.LittleEndian

func str(s string) []byte {
	return append(le.AppendUint64(nil, uint64(len(s))), s...)
}

func nums[T any](v ...T) []byte {
	b, err := binary.Append(nil, le, v)
	if err != nil {
		panic(err)
	}
	return b
}

func strs(v ...string) []byte {
	var b []byte
	for _, s := range v {
		b = append(b, str(s)...)
	}
	return b
}

// arr encodes an array value whose element bytes are already in body.
func arr(elem uint32, n int, body []byte) []byte {
	b := le.AppendUint32(nil, elem)
	b = le.AppendUint64(b, uint64(n))
	return append(b, body...)
}

type kv struct {
	key  string
	typ  uint32
	body []byte
}

type tensorInfo struct {
	name   string
	dims   []uint64 // ggml order
	typ    uint32
	offset uint64
}

// spec describes a GGUF file; tests change one part of it at a time.
type spec struct {
	magic   string
	version uint32
	nt, nk  int // forged counts when >= 0
	kvs     []kv
	infos   []tensorInfo
	align   int
	data    []byte
}

func (s *spec) set(key string, typ uint32, body []byte) {
	for i := range s.kvs {
		if s.kvs[i].key == key {
			s.kvs[i] = kv{key, typ, body}
			return
		}
	}
	s.kvs = append(s.kvs, kv{key, typ, body})
}

func (s *spec) drop(prefix string) {
	s.kvs = slices.DeleteFunc(s.kvs, func(k kv) bool { return strings.HasPrefix(k.key, prefix) })
}

func (s *spec) bytes() []byte {
	nt, nk := len(s.infos), len(s.kvs)
	if s.nt >= 0 {
		nt = s.nt
	}
	if s.nk >= 0 {
		nk = s.nk
	}
	b := []byte(s.magic)
	b = le.AppendUint32(b, s.version)
	b = le.AppendUint64(b, uint64(nt))
	b = le.AppendUint64(b, uint64(nk))
	for _, k := range s.kvs {
		b = append(b, str(k.key)...)
		b = le.AppendUint32(b, k.typ)
		b = append(b, k.body...)
	}
	for _, t := range s.infos {
		b = append(b, str(t.name)...)
		b = le.AppendUint32(b, uint32(len(t.dims)))
		b = append(b, nums(t.dims...)...)
		b = le.AppendUint32(b, t.typ)
		b = le.AppendUint64(b, t.offset)
	}
	for len(b)%s.align != 0 {
		b = append(b, 0)
	}
	return append(b, s.data...)
}

// synthetic mirrors the layout of the real files: aliases for long names,
// real shapes in the metadata, and files embedded with N+1 offsets.
func synthetic() *spec {
	q8 := nums[uint16](0x3800) // block 0: scale 0.5
	for i := range 32 {
		q8 = append(q8, byte(int8(i-16)))
	}
	q8 = append(q8, nums[uint16](0xc000)...) // block 1: scale -2
	for i := range 32 {
		q8 = append(q8, byte(int8(-128+i)))
	}
	data := make([]byte, 192)
	copy(data[0:], q8)                                              // 68 bytes
	copy(data[96:], nums[uint16](0x3c00, 0xc000, 0x0001, 0x7bff))   // F16
	copy(data[128:], nums[uint16](0x3f80, 0xc000, 0x4049, 0x0000))  // BF16
	copy(data[160:], nums[float32](1.5, -2.25, 0, math.MaxFloat32)) // F32

	return &spec{
		magic: "GGUF", version: 3, nt: -1, nk: -1, align: 32, data: data,
		kvs: []kv{
			{"general.architecture", 8, str("audiocpp")},
			{"audiocpp.weight_type", 8, str("q8_0")},
			{"audiocpp.embedded_files.names", 9, arr(8, 2, strs("config.json", "dir/empty.txt"))},
			{"audiocpp.embedded_files.offsets", 9, arr(10, 3, nums[uint64](0, 7, 7))},
			{"audiocpp.embedded_files.data", 9, arr(0, 7, []byte(`{"a":1}`))},
			{"audiocpp.tensor_names", 9, arr(8, 4, strs("m/q8.weight", "m/a.very.long.name", "m/bf16", "m/f32"))},
			{"audiocpp.tensor_ranks", 9, arr(5, 4, nums[int32](2, 3, 1, 2))},
			{"audiocpp.tensor_shapes", 9, arr(11, 8, nums[int64](2, 32, 1, 4, 1, 4, 2, 2))},
		},
		infos: []tensorInfo{
			{"m/q8.weight", []uint64{32, 2}, TypeQ8_0, 0},
			{"_audiocpp.1", []uint64{4}, TypeF16, 96},
			{"m/bf16", []uint64{4}, TypeBF16, 128},
			{"m/f32", []uint64{2, 2}, TypeF32, 160},
		},
	}
}

func mustParse(t *testing.T, raw []byte) *File {
	t.Helper()
	f, err := Parse(raw)
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	return f
}

func checkSynthetic(t *testing.T, f *File) {
	t.Helper()
	if f.Architecture != "audiocpp" || f.WeightType != "q8_0" {
		t.Errorf("architecture %q, weight type %q", f.Architecture, f.WeightType)
	}
	if len(f.EmbeddedFiles) != 2 || string(f.EmbeddedFiles["config.json"]) != `{"a":1}` {
		t.Errorf("embedded files = %q", f.EmbeddedFiles)
	}
	if b, ok := f.EmbeddedFiles["dir/empty.txt"]; !ok || len(b) != 0 {
		t.Errorf("empty embedded file = %q, %v", b, ok)
	}

	want := []struct {
		name  string
		typ   uint32
		shape []int
		vals  []float32
	}{
		{"m/q8.weight", TypeQ8_0, []int{2, 32}, nil},
		{"m/a.very.long.name", TypeF16, []int{1, 4, 1}, []float32{1, -2, 0x1p-24, 65504}},
		{"m/bf16", TypeBF16, []int{4}, []float32{1, -2, 3.140625, 0}},
		{"m/f32", TypeF32, []int{2, 2}, []float32{1.5, -2.25, 0, math.MaxFloat32}},
	}
	for i := range 32 {
		want[0].vals = append(want[0].vals, 0.5*float32(i-16))
	}
	for i := range 32 {
		want[0].vals = append(want[0].vals, -2*float32(i-128))
	}
	if len(f.Tensors) != len(want) || len(f.TensorOrder) != len(want) {
		t.Fatalf("%d tensors, order %q", len(f.Tensors), f.TensorOrder)
	}
	for i, w := range want {
		ten := f.Tensors[w.name]
		if ten == nil || f.TensorOrder[i] != w.name {
			t.Fatalf("tensor %d %q missing or out of order: %q", i, w.name, f.TensorOrder)
		}
		if ten.Name != w.name || ten.GGMLType != w.typ || !slices.Equal(ten.Shape, w.shape) || ten.NumElems() != len(w.vals) {
			t.Errorf("tensor %q: type %d, shape %v, %d elements", ten.Name, ten.GGMLType, ten.Shape, ten.NumElems())
		}
		got, err := ten.ToF32Slice()
		if err != nil || !slices.Equal(got, w.vals) {
			t.Errorf("%s: ToF32Slice = %v, %v; want %v", w.name, got, err, w.vals)
		}
	}
}

func TestParseSyntheticGGUFv3(t *testing.T) {
	f := mustParse(t, synthetic().bytes())
	checkSynthetic(t, f)

	q, err := f.Tensors["m/q8.weight"].ToQ8Matrix()
	if err != nil {
		t.Fatal(err)
	}
	if q.Rows != 2 || q.Cols != 32 || q.Blocks != 1 || !slices.Equal(q.Scales, []float32{0.5, -2}) || len(q.Qs) != 2 {
		t.Fatalf("Q8Matrix = %+v", q)
	}
	for i := range 32 {
		if q.Qs[0][i] != int8(i-16) || q.Qs[1][i] != int8(i-128) {
			t.Fatalf("Qs = %v", q.Qs)
		}
	}
	m, err := f.Tensors["m/f32"].ToF32Matrix()
	if err != nil || m.Rows != 2 || m.Cols != 2 || !slices.Equal(m.Data, []float32{1.5, -2.25, 0, math.MaxFloat32}) {
		t.Fatalf("ToF32Matrix = %+v, %v", m, err)
	}
	m, err = f.Tensors["m/q8.weight"].ToF32Matrix()
	if err != nil || m.Rows != 2 || m.Cols != 32 || m.Data[0] != -8 || m.Data[32] != 256 {
		t.Fatalf("ToF32Matrix of Q8_0 = %+v, %v", m, err)
	}
}

func TestParseVersion2(t *testing.T) {
	s := synthetic()
	s.version = 2
	checkSynthetic(t, mustParse(t, s.bytes()))
}

func TestParseWithoutAudiocppMetadata(t *testing.T) {
	s := synthetic()
	s.drop("audiocpp.")
	f := mustParse(t, s.bytes())
	if f.WeightType != "" || f.EmbeddedFiles == nil || len(f.EmbeddedFiles) != 0 {
		t.Errorf("weight type %q, embedded files %v", f.WeightType, f.EmbeddedFiles)
	}
	if !slices.Equal(f.TensorOrder, []string{"m/q8.weight", "_audiocpp.1", "m/bf16", "m/f32"}) {
		t.Errorf("order = %q", f.TensorOrder)
	}
	if got := f.Tensors["m/q8.weight"].Shape; !slices.Equal(got, []int{2, 32}) {
		t.Errorf("shape = %v, want the ggml dims reversed", got)
	}
}

func TestParseSkipsEveryValueType(t *testing.T) {
	s := synthetic()
	sizes := []int{1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8}
	for typ, size := range sizes {
		if size == 0 {
			continue
		}
		name := string(rune('a' + typ))
		s.set("x.scalar."+name, uint32(typ), make([]byte, size))
		s.set("x.array."+name, 9, arr(uint32(typ), 3, make([]byte, 3*size)))
	}
	nested := append(arr(4, 2, nums[uint32](1, 2)), arr(8, 1, strs("s"))...)
	s.set("x.nested", 9, arr(9, 2, nested))
	s.set("x.empty", 9, arr(8, 0, nil))
	checkSynthetic(t, mustParse(t, s.bytes()))
}

func TestParseCustomAlignment(t *testing.T) {
	s := synthetic()
	s.set("general.alignment", 4, nums[uint32](64))
	s.align = 64
	s.data = make([]byte, 256)
	for i := range s.infos {
		s.infos[i].offset = uint64(i * 64)
		s.infos[i].dims = []uint64{4}
		s.infos[i].typ = TypeF16
		s.data[i*64+1] = 0x3c
	}
	s.drop("audiocpp.tensor_")
	f := mustParse(t, s.bytes())
	for _, name := range f.TensorOrder {
		if v, err := f.Tensors[name].ToF32Slice(); err != nil || v[0] != 1 {
			t.Errorf("%s = %v, %v", name, v, err)
		}
	}
}

func TestParseRejectsTruncatedAndBadMagic(t *testing.T) {
	raw := synthetic().bytes()
	// The last tensor ends 16 bytes before the end of the padded data.
	for n := range len(raw) - 16 {
		if _, err := Parse(raw[:n]); err == nil {
			t.Fatalf("Parse accepted the first %d of %d bytes", n, len(raw))
		}
	}

	huge := nums[uint64](math.MaxUint64)
	nestedDeep := func(depth int) []byte {
		return append(bytes.Repeat(arr(9, 1, nil), depth), arr(0, 0, nil)...)
	}
	tests := map[string]func(s *spec){
		"bad magic":        func(s *spec) { s.magic = "GGML" },
		"version 1":        func(s *spec) { s.version = 1 },
		"version 99":       func(s *spec) { s.version = 99 },
		"big endian":       func(s *spec) { s.version = 3 << 24 },
		"forged nt":        func(s *spec) { s.nt = math.MaxInt },
		"forged nk":        func(s *spec) { s.nk = math.MaxInt },
		"one tensor short": func(s *spec) { s.nt = 3 },

		"unknown value type":   func(s *spec) { s.set("x", 13, nil) },
		"unknown element type": func(s *spec) { s.set("x", 9, arr(13, 0, nil)) },
		"forged string length": func(s *spec) { s.set("x", 8, huge) },
		"forged array length":  func(s *spec) { s.set("x", 9, append(nums[uint32](10), huge...)) },
		"array size overflow":  func(s *spec) { s.set("x", 9, append(nums[uint32](10), nums[uint64](1<<61)...)) },
		"forged string array":  func(s *spec) { s.set("x", 9, append(nums[uint32](8), huge...)) },
		"forged nested array":  func(s *spec) { s.set("x", 9, append(nums[uint32](9), huge...)) },
		"arrays nested deeply": func(s *spec) { s.set("x", 9, nestedDeep(100_000)) },
		"duplicate key":        func(s *spec) { s.kvs = append(s.kvs, s.kvs[0]) },
		"architecture type":    func(s *spec) { s.set("general.architecture", 4, nums[uint32](1)) },
		"weight type type":     func(s *spec) { s.set("audiocpp.weight_type", 4, nums[uint32](1)) },
		"alignment zero":       func(s *spec) { s.set("general.alignment", 4, nums[uint32](0)) },
		"alignment 48": func(s *spec) {
			*s = spec{magic: "GGUF", version: 3, nt: -1, nk: -1, align: 48}
			s.set("general.alignment", 4, nums[uint32](48))
		},
		"alignment as u64":      func(s *spec) { s.set("general.alignment", 10, nums[uint64](32)) },
		"alignment beyond data": func(s *spec) { s.set("general.alignment", 4, nums[uint32](1<<31)) },

		"five dims":              func(s *spec) { s.infos[1].dims = []uint64{4, 1, 1, 1, 1} },
		"zero dim":               func(s *spec) { s.drop("audiocpp.tensor_"); s.infos[1].dims = []uint64{0} },
		"huge dim":               func(s *spec) { s.infos[1].dims = []uint64{math.MaxUint64} },
		"product overflow":       func(s *spec) { s.infos[1].dims = []uint64{1 << 32, 1 << 32} },
		"byte size overflow":     func(s *spec) { s.drop("audiocpp.tensor_"); s.infos[3].dims = []uint64{1<<62 + 1} },
		"unsupported type":       func(s *spec) { s.infos[1].typ = 2 },
		"partial Q8_0 row":       func(s *spec) { s.infos[0].dims = []uint64{2, 32} },
		"duplicate stored name":  func(s *spec) { s.infos[1].name = "m/f32" },
		"unaligned offset":       func(s *spec) { s.infos[1].offset = 97 },
		"offset past the end":    func(s *spec) { s.infos[1].offset = 192 + 32 },
		"offset overflow":        func(s *spec) { s.infos[1].offset = math.MaxUint64 - 31 },
		"tensor crosses the end": func(s *spec) { s.infos[0].offset = 160 },
		"same offset":            func(s *spec) { s.infos[3].offset = 128 },
		"overlap":                func(s *spec) { s.infos[1].offset = 64 }, // the first one has 68 bytes

		"names missing":      func(s *spec) { s.drop("audiocpp.tensor_names") },
		"ranks missing":      func(s *spec) { s.drop("audiocpp.tensor_ranks") },
		"shapes missing":     func(s *spec) { s.drop("audiocpp.tensor_shapes") },
		"names count":        func(s *spec) { s.set("audiocpp.tensor_names", 9, arr(8, 5, strs("a", "b", "c", "d", "e"))) },
		"duplicate name":     func(s *spec) { s.set("audiocpp.tensor_names", 9, arr(8, 4, strs("a", "b", "c", "a"))) },
		"names type":         func(s *spec) { s.set("audiocpp.tensor_names", 8, str("a")) },
		"ranks count":        func(s *spec) { s.set("audiocpp.tensor_ranks", 9, arr(5, 3, nums[int32](2, 3, 1))) },
		"ranks element type": func(s *spec) { s.set("audiocpp.tensor_ranks", 9, arr(4, 4, nums[uint32](2, 3, 1, 2))) },
		"negative rank":      func(s *spec) { s.set("audiocpp.tensor_ranks", 9, arr(5, 4, nums[int32](2, -1, 1, 2))) },
		"rank too large":     func(s *spec) { s.set("audiocpp.tensor_ranks", 9, arr(5, 4, nums[int32](2, 3, 1, 3))) },
		"shapes left over": func(s *spec) {
			s.set("audiocpp.tensor_shapes", 9, arr(11, 9, nums[int64](2, 32, 1, 4, 1, 4, 2, 2, 1)))
		},
		"element count": func(s *spec) {
			s.set("audiocpp.tensor_shapes", 9, arr(11, 8, nums[int64](2, 32, 1, 4, 1, 5, 2, 2)))
		},
		"negative shape": func(s *spec) {
			s.set("audiocpp.tensor_shapes", 9, arr(11, 8, nums[int64](2, 32, 1, 4, 1, 4, -2, -2)))
		},

		"file names missing":   func(s *spec) { s.drop("audiocpp.embedded_files.names") },
		"file offsets missing": func(s *spec) { s.drop("audiocpp.embedded_files.offsets") },
		"file data missing":    func(s *spec) { s.drop("audiocpp.embedded_files.data") },
		"file offsets count":   func(s *spec) { s.set("audiocpp.embedded_files.offsets", 9, arr(10, 2, nums[uint64](0, 7))) },
		"file offsets order":   func(s *spec) { s.set("audiocpp.embedded_files.offsets", 9, arr(10, 3, nums[uint64](0, 8, 7))) },
		"file offsets reversed": func(s *spec) {
			s.set("audiocpp.embedded_files.names", 9, arr(8, 3, strs("a", "b", "c")))
			s.set("audiocpp.embedded_files.offsets", 9, arr(10, 4, nums[uint64](0, 5, 3, 7)))
		},
		"file offsets past end": func(s *spec) { s.set("audiocpp.embedded_files.offsets", 9, arr(10, 3, nums[uint64](0, 7, 8))) },
		"file offsets short":    func(s *spec) { s.set("audiocpp.embedded_files.offsets", 9, arr(10, 3, nums[uint64](0, 1, 6))) },
		"file offsets start":    func(s *spec) { s.set("audiocpp.embedded_files.offsets", 9, arr(10, 3, nums[uint64](1, 7, 7))) },
		"duplicate file name":   func(s *spec) { s.set("audiocpp.embedded_files.names", 9, arr(8, 2, strs("a", "a"))) },
	}
	for name, change := range tests {
		t.Run(name, func(t *testing.T) {
			s := synthetic()
			change(s)
			if _, err := Parse(s.bytes()); err == nil {
				t.Error("Parse succeeded, want an error")
			} else {
				t.Log(err)
			}
		})
	}
}

// The tensors can be in any order in the data, and end where the next one begins.
func TestParseTensorOrder(t *testing.T) {
	s := synthetic()
	s.infos[3].typ, s.infos[3].dims = TypeF16, []uint64{16} // 32 bytes at 96
	s.infos[3].offset, s.infos[1].offset = 96, 160
	s.drop("audiocpp.tensor_")
	f := mustParse(t, s.bytes())
	if want := []string{"m/q8.weight", "_audiocpp.1", "m/bf16", "m/f32"}; !slices.Equal(f.TensorOrder, want) {
		t.Errorf("tensors %q, want %q", f.TensorOrder, want)
	}
}

// A forged count must fail before memory is reserved for it.
func TestParseForgedCountsDoNotAllocate(t *testing.T) {
	const forged = 1 << 30
	array := func(elem uint32) []byte { return append(nums(elem), nums[uint64](forged)...) }
	for name, change := range map[string]func(s *spec){
		"tensors": func(s *spec) { s.nt = forged },
		"values":  func(s *spec) { s.nk = forged },
		"string":  func(s *spec) { s.set("audiocpp.weight_type", 8, nums[uint64](forged)) },
		"names":   func(s *spec) { s.set("audiocpp.tensor_names", 9, array(8)) },
		"ranks":   func(s *spec) { s.set("audiocpp.tensor_ranks", 9, array(5)) },
		"shapes":  func(s *spec) { s.set("audiocpp.tensor_shapes", 9, array(11)) },
		"rank":    func(s *spec) { s.set("audiocpp.tensor_ranks", 9, arr(5, 4, nums[int32](2, math.MaxInt32, 1, 2))) },
		"dim":     func(s *spec) { s.infos[3].dims = []uint64{forged} },
	} {
		s := synthetic()
		change(s)
		raw := s.bytes()
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		_, err := Parse(raw)
		runtime.ReadMemStats(&after)
		if err == nil {
			t.Errorf("%s: Parse succeeded", name)
		}
		if got := after.TotalAlloc - before.TotalAlloc; got > 256<<10 {
			t.Errorf("%s: Parse allocated %d bytes for a %d byte file", name, got, len(raw))
		}
	}
}

func TestTensorConversionErrors(t *testing.T) {
	q8 := func(shape ...int) *Tensor {
		return &Tensor{Name: "q", Shape: shape, GGMLType: TypeQ8_0, Data: make([]byte, 68)}
	}
	for name, ten := range map[string]*Tensor{
		"rank 1":             q8(64),
		"rank 3":             q8(1, 2, 32),
		"cols not a block":   q8(4, 16),
		"data too short":     q8(3, 32),
		"negative dims":      q8(-2, -32),
		"overflowing dims":   q8(math.MaxInt, 32),
		"not Q8_0":           {Name: "f", Shape: []int{1, 32}, GGMLType: TypeF16, Data: make([]byte, 64)},
		"unsupported type 2": {Name: "x", Shape: []int{1, 32}, GGMLType: 2, Data: make([]byte, 18)},
	} {
		if _, err := ten.ToQ8Matrix(); err == nil {
			t.Errorf("%s: ToQ8Matrix succeeded", name)
		}
	}
	for name, ten := range map[string]*Tensor{
		"data too short":   {Shape: []int{4}, GGMLType: TypeF32, Data: make([]byte, 15)},
		"data too long":    {Shape: []int{4}, GGMLType: TypeBF16, Data: make([]byte, 9)},
		"partial block":    {Shape: []int{33}, GGMLType: TypeQ8_0, Data: make([]byte, 34)},
		"unsupported type": {Shape: []int{4}, GGMLType: 2, Data: make([]byte, 16)},
		"overflowing dims": {Shape: []int{math.MaxInt, 4}, GGMLType: TypeF32},
	} {
		if _, err := ten.ToF32Slice(); err == nil {
			t.Errorf("%s: ToF32Slice succeeded", name)
		}
	}
	if _, err := q8(64).ToF32Matrix(); err == nil {
		t.Error("ToF32Matrix accepted rank 1")
	}
}

func TestToQ8MatrixBlockOrder(t *testing.T) {
	const rows, cols = 2, 96
	var data []byte
	for b := range rows * cols / 32 {
		data = append(data, nums[uint16](0x3c00+uint16(b))...)
		for range 32 {
			data = append(data, byte(b))
		}
	}
	q, err := (&Tensor{Shape: []int{rows, cols}, GGMLType: TypeQ8_0, Data: data}).ToQ8Matrix()
	if err != nil || q.Blocks != 3 {
		t.Fatalf("Q8Matrix = %+v, %v", q, err)
	}
	for r := range rows {
		for b := range q.Blocks {
			i := r*q.Blocks + b
			if q.Scales[i] != 1+float32(i)/1024 || q.Qs[i][0] != int8(i) || q.Qs[i][31] != int8(i) {
				t.Errorf("row %d block %d: scale %v, q %v", r, b, q.Scales[i], q.Qs[i])
			}
		}
	}
}

func TestF16ToF32(t *testing.T) {
	inf := math.Inf(1)
	for h := range 1 << 16 {
		sign, exp, man := 1.0, h>>10&0x1f, float64(h&0x3ff)
		if h&0x8000 != 0 {
			sign = -1
		}
		var want float64
		switch {
		case exp == 0:
			want = math.Copysign(math.Ldexp(man, -24), sign)
		case exp < 31:
			want = sign * math.Ldexp(1024+man, exp-25)
		case man == 0:
			want = sign * inf
		default:
			want = math.NaN()
		}
		got := F16ToF32(uint16(h))
		if math.IsNaN(want) {
			if got == got {
				t.Fatalf("F16ToF32(%#04x) = %v, want NaN", h, got)
			}
		} else if math.Float32bits(got) != math.Float32bits(float32(want)) {
			t.Fatalf("F16ToF32(%#04x) = %v, want %v", h, got, want)
		}
	}
}

func TestBF16ToF32(t *testing.T) {
	for h, want := range map[uint16]float32{
		0x0000: 0, 0x3f80: 1, 0xbf80: -1, 0x4049: 3.140625,
		0x0001: 0x1p-133, 0x7f80: float32(math.Inf(1)), 0xff80: float32(math.Inf(-1)),
	} {
		if got := BF16ToF32(h); got != want {
			t.Errorf("BF16ToF32(%#04x) = %v, want %v", h, got, want)
		}
	}
	if got := BF16ToF32(0x8000); got != 0 || !math.Signbit(float64(got)) {
		t.Errorf("BF16ToF32(0x8000) = %v, want -0", got)
	}
	if got := BF16ToF32(0x7fc0); got == got {
		t.Errorf("BF16ToF32(0x7fc0) = %v, want NaN", got)
	}
}

func TestLoad(t *testing.T) {
	path := filepath.Join(t.TempDir(), "m.gguf")
	if _, err := Load(path); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("Load of a missing file = %v", err)
	}
	if err := os.WriteFile(path, synthetic().bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
	f, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	checkSynthetic(t, f)
	if err := os.WriteFile(path, []byte("GGUF"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(path); err == nil || !strings.Contains(err.Error(), path) {
		t.Errorf("Load of a bad file = %v, want an error naming the path", err)
	}
}

// TestLoadLocalQ8GGUFIfPresent runs on a real model file: the one named by
// VIENEU_TEST_GGUF (Q8_0 or BF16), or the local engine's.
func TestLoadLocalQ8GGUFIfPresent(t *testing.T) {
	path := os.Getenv("VIENEU_TEST_GGUF")
	if path == "" {
		path = filepath.Join("..", "..", ".scratch", "vieneu-app", "engine", "q8.gguf")
		if _, err := os.Stat(path); errors.Is(err, fs.ErrNotExist) {
			t.Skipf("no real model: %s is absent and VIENEU_TEST_GGUF is not set", path)
		}
	}
	f, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%s: architecture %q, weight type %q", path, f.Architecture, f.WeightType)
	if f.WeightType != "q8_0" && f.WeightType != "bf16" {
		t.Errorf("weight type = %q", f.WeightType)
	}
	if len(f.Tensors) != 539 || len(f.TensorOrder) != 539 {
		t.Errorf("%d tensors, %d in order, want 539", len(f.Tensors), len(f.TensorOrder))
	}

	files := []string{"config.json", "special_tokens_map.json", "speech_tokenizer/config.json", "tokenizer.json", "tokenizer_config.json"}
	if len(f.EmbeddedFiles) != len(files) {
		t.Errorf("%d embedded files, want %d", len(f.EmbeddedFiles), len(files))
	}
	for _, name := range files {
		if !json.Valid(f.EmbeddedFiles[name]) {
			t.Errorf("embedded file %s is missing or not JSON (%d bytes)", name, len(f.EmbeddedFiles[name]))
		}
	}

	const gate = "model_weights/semantic_backbone.layers.0.mlp.gate_proj.weight"
	if ten := f.Tensors[gate]; ten == nil {
		t.Errorf("no tensor %s", gate)
	} else {
		if !slices.Equal(ten.Shape, []int{3072, 768}) {
			t.Errorf("%s: shape %v, want [3072 768]", gate, ten.Shape)
		}
		if f.WeightType == "q8_0" && ten.GGMLType != TypeQ8_0 {
			t.Errorf("%s: type %d, want Q8_0", gate, ten.GGMLType)
		}
	}

	types := map[uint32]int{}
	for _, name := range f.TensorOrder {
		ten := f.Tensors[name]
		types[ten.GGMLType]++
		vals, err := ten.ToF32Slice()
		if err != nil {
			t.Error(err)
			continue
		}
		if len(vals) != ten.NumElems() {
			t.Errorf("%s: %d values for shape %v", name, len(vals), ten.Shape)
		}
		if i := slices.IndexFunc(vals, func(v float32) bool { return v-v != 0 }); i >= 0 {
			t.Errorf("%s: value %d is %v", name, i, vals[i])
		}
		if ten.GGMLType != TypeQ8_0 || len(ten.Shape) != 2 {
			continue
		}
		q, err := ten.ToQ8Matrix()
		if err != nil {
			t.Error(err)
			continue
		}
		for i, v := range vals {
			if got := q.Scales[i/32] * float32(q.Qs[i/32][i%32]); got != v {
				t.Errorf("%s: element %d is %v in Q8Matrix, %v in ToF32Slice", name, i, got, v)
				break
			}
		}
	}
	t.Logf("tensors by type: %v", types)
}

func FuzzParse(f *testing.F) {
	raw := synthetic().bytes()
	f.Add(raw)
	f.Add(raw[:len(raw)/2])
	plain := synthetic()
	plain.drop("audiocpp.")
	plain.set("x.nested", 9, arr(9, 1, arr(8, 1, strs("s"))))
	f.Add(plain.bytes())
	f.Fuzz(func(t *testing.T, raw []byte) {
		file, err := Parse(raw)
		if err != nil {
			return
		}
		if len(file.Tensors) != len(file.TensorOrder) {
			t.Fatalf("%d tensors, %d in order", len(file.Tensors), len(file.TensorOrder))
		}
		for _, name := range file.TensorOrder {
			ten := file.Tensors[name]
			vals, err := ten.ToF32Slice()
			if err != nil || len(vals) != ten.NumElems() {
				t.Fatalf("%q: %d values for shape %v: %v", name, len(vals), ten.Shape, err)
			}
			if q, err := ten.ToQ8Matrix(); err == nil && len(q.Qs)*32 != len(vals) {
				t.Fatalf("%q: %d blocks for shape %v", name, len(q.Qs), ten.Shape)
			}
		}
	})
}
