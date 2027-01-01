// Package gguf reads GGUF v2 and v3 model files, including the audiocpp.*
// metadata that restores long tensor names and PyTorch shapes and embeds
// configuration files. Input is treated as untrusted.
package gguf

import (
	"cmp"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"slices"
)

// GGUF metadata value types that need special handling.
const (
	valUint8  uint32 = 0
	valUint32 uint32 = 4
	valInt32  uint32 = 5
	valString uint32 = 8
	valArray  uint32 = 9
	valUint64 uint32 = 10
	valInt64  uint32 = 11
)

// valSize is the size of each fixed-size value type, 0 for strings and arrays.
var valSize = [13]int{1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8}

const (
	defaultAlignment = 32
	maxDims          = 4 // GGML_MAX_DIMS
	maxArrayDepth    = 8
)

// File is a parsed GGUF file.
type File struct {
	Architecture string // general.architecture
	WeightType   string // audiocpp.weight_type
	// EmbeddedFiles maps a file name to its content, which may alias the
	// buffer given to Parse. It is empty if the file embeds none.
	EmbeddedFiles map[string][]byte
	// Tensors is keyed by canonical name (audiocpp.tensor_names), or by
	// stored name if the file has no such metadata.
	Tensors     map[string]*Tensor
	TensorOrder []string // keys of Tensors in file order
}

// Load reads and parses the GGUF file at path.
func Load(path string) (*File, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("gguf: %w", err)
	}
	f, err := Parse(raw)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return f, nil
}

// Parse parses a whole GGUF file held in memory. The result may alias raw, so
// raw must not be modified afterwards.
func Parse(raw []byte) (*File, error) {
	f, err := parse(raw)
	if err != nil {
		return nil, fmt.Errorf("gguf: %w", err)
	}
	return f, nil
}

func parse(raw []byte) (*File, error) {
	r := &reader{raw: raw}
	magic, err := r.take(4)
	if err != nil {
		return nil, err
	}
	if string(magic) != "GGUF" {
		return nil, fmt.Errorf("bad magic %q", magic)
	}
	version, err := r.u32()
	if err != nil {
		return nil, err
	}
	if version != 2 && version != 3 {
		return nil, fmt.Errorf("unsupported version %d", version)
	}
	numTensors, err := r.u64()
	if err != nil {
		return nil, err
	}
	numKVs, err := r.u64()
	if err != nil {
		return nil, err
	}

	kvs := map[string]value{}
	for range numKVs {
		key, err := r.str()
		if err != nil {
			return nil, err
		}
		if _, dup := kvs[key]; dup {
			return nil, fmt.Errorf("duplicate metadata key %q", key)
		}
		typ, err := r.u32()
		if err != nil {
			return nil, err
		}
		if kvs[key], err = r.value(typ, 0); err != nil {
			return nil, fmt.Errorf("metadata %q: %w", key, err)
		}
	}

	f := &File{Tensors: map[string]*Tensor{}}
	if f.Architecture, err = stringKV(kvs, "general.architecture"); err != nil {
		return nil, err
	}
	if f.WeightType, err = stringKV(kvs, "audiocpp.weight_type"); err != nil {
		return nil, err
	}
	if f.EmbeddedFiles, err = embeddedFiles(kvs); err != nil {
		return nil, err
	}
	align := uint64(defaultAlignment)
	if v, ok := kvs["general.alignment"]; ok {
		if v.typ != valUint32 {
			return nil, fmt.Errorf("general.alignment has value type %d, want uint32", v.typ)
		}
		align = uint64(binary.LittleEndian.Uint32(v.body))
		if align == 0 || align&(align-1) != 0 {
			return nil, fmt.Errorf("general.alignment %d is not a power of two", align)
		}
	}

	tensors, offsets, err := r.tensorInfos(numTensors)
	if err != nil {
		return nil, err
	}
	if err := applyTensorMetadata(kvs, tensors); err != nil {
		return nil, err
	}

	dataStart := (uint64(r.pos) + align - 1) &^ (align - 1)
	data := raw[min(dataStart, uint64(len(raw))):]
	type span struct {
		start, end uint64
		name       string
	}
	spans := make([]span, 0, len(tensors))
	for i, t := range tensors {
		size, err := byteSize(t.GGMLType, t.NumElems())
		if err != nil {
			return nil, fmt.Errorf("tensor %q: %w", t.Name, err)
		}
		off := offsets[i]
		if off%align != 0 {
			return nil, fmt.Errorf("tensor %q: offset %d is not aligned to %d", t.Name, off, align)
		}
		if off > uint64(len(data)) || uint64(size) > uint64(len(data))-off {
			return nil, fmt.Errorf("tensor %q: %d bytes at offset %d exceed the %d bytes of tensor data", t.Name, size, off, len(data))
		}
		t.Data = slices.Clip(data[off:][:size])
		if _, dup := f.Tensors[t.Name]; dup {
			return nil, fmt.Errorf("duplicate tensor name %q", t.Name)
		}
		f.Tensors[t.Name] = t
		f.TensorOrder = append(f.TensorOrder, t.Name)
		spans = append(spans, span{off, off + uint64(size), t.Name})
	}
	// Many tensors in the same bytes would make a small file take gigabytes when they
	// are unpacked. None is empty, so that it is enough to look at neighbours.
	slices.SortFunc(spans, func(a, b span) int { return cmp.Compare(a.start, b.start) })
	for i := 1; i < len(spans); i++ {
		if spans[i].start < spans[i-1].end {
			return nil, fmt.Errorf("tensors %q and %q overlap", spans[i-1].name, spans[i].name)
		}
	}
	return f, nil
}

// tensorInfos reads n tensor descriptions. The tensors have their stored names
// and reversed ggml dimensions, and no Data yet.
func (r *reader) tensorInfos(n uint64) (tensors []*Tensor, offsets []uint64, err error) {
	seen := map[string]bool{}
	for range n {
		name, err := r.str()
		if err != nil {
			return nil, nil, err
		}
		if seen[name] {
			return nil, nil, fmt.Errorf("duplicate stored tensor name %q", name)
		}
		seen[name] = true
		numDims, err := r.u32()
		if err != nil {
			return nil, nil, err
		}
		if numDims > maxDims {
			return nil, nil, fmt.Errorf("tensor %q has %d dimensions, at most %d are allowed", name, numDims, maxDims)
		}
		shape := make([]int, numDims)
		for i := range shape {
			d, err := r.u64()
			if err != nil {
				return nil, nil, err
			}
			if d > math.MaxInt {
				return nil, nil, fmt.Errorf("tensor %q has a dimension of %d", name, d)
			}
			shape[len(shape)-1-i] = int(d) // ggml lists the contiguous dimension first
		}
		typ, err := r.u32()
		if err != nil {
			return nil, nil, err
		}
		off, err := r.u64()
		if err != nil {
			return nil, nil, err
		}
		if _, ok := elemCount(shape); !ok {
			return nil, nil, fmt.Errorf("tensor %q has an invalid shape %v", name, shape)
		}
		// Checked here because the metadata may replace the stored shape.
		if typ == TypeQ8_0 && (numDims == 0 || shape[numDims-1]%q8BlockLen != 0) {
			return nil, nil, fmt.Errorf("tensor %q: rows of shape %v do not fill whole Q8_0 blocks", name, shape)
		}
		tensors = append(tensors, &Tensor{Name: name, Shape: shape, GGMLType: typ})
		offsets = append(offsets, off)
	}
	return tensors, offsets, nil
}

// applyTensorMetadata replaces stored names and shapes with the canonical ones.
// ggml limits the length of a name and can drop outer dimensions of 1, so the
// stored ones can be an alias and a shape of another rank.
func applyTensorMetadata(kvs map[string]value, tensors []*Tensor) error {
	arrays, err := arrayKVs(kvs,
		arrayKey{"audiocpp.tensor_names", valString},
		arrayKey{"audiocpp.tensor_ranks", valInt32},
		arrayKey{"audiocpp.tensor_shapes", valInt64})
	if err != nil || arrays == nil {
		return err
	}
	names, ranks, shapes := arrays[0], arrays[1], arrays[2]
	if names.n != len(tensors) || ranks.n != len(tensors) {
		return fmt.Errorf("metadata has %d tensor names and %d ranks for %d tensors", names.n, ranks.n, len(tensors))
	}
	nameReader := reader{raw: names.body}
	dims := shapes.body
	for i, t := range tensors {
		name, err := nameReader.str()
		if err != nil {
			return err
		}
		rank := int32(binary.LittleEndian.Uint32(ranks.body[4*i:]))
		if rank < 0 || int64(rank) > int64(len(dims)/8) {
			return fmt.Errorf("tensor %q has rank %d but %d dimensions are left in audiocpp.tensor_shapes", name, rank, len(dims)/8)
		}
		shape := make([]int, rank)
		for j := range shape {
			d := int64(binary.LittleEndian.Uint64(dims[8*j:]))
			if d < 1 || d > math.MaxInt {
				return fmt.Errorf("tensor %q has a dimension of %d", name, d)
			}
			shape[j] = int(d)
		}
		dims = dims[8*len(shape):]
		if n, ok := elemCount(shape); !ok || n != t.NumElems() {
			return fmt.Errorf("tensor %q has shape %v in the metadata but %v in the file", name, shape, t.Shape)
		}
		t.Name, t.Shape = name, shape
	}
	if len(dims) != 0 {
		return fmt.Errorf("%d dimensions left over in audiocpp.tensor_shapes", len(dims)/8)
	}
	return nil
}

// embeddedFiles splits audiocpp.embedded_files.data. File i spans offsets i to
// i+1, so there is one offset more than there are files.
func embeddedFiles(kvs map[string]value) (map[string][]byte, error) {
	files := map[string][]byte{}
	arrays, err := arrayKVs(kvs,
		arrayKey{"audiocpp.embedded_files.names", valString},
		arrayKey{"audiocpp.embedded_files.offsets", valUint64},
		arrayKey{"audiocpp.embedded_files.data", valUint8})
	if err != nil || arrays == nil {
		return files, err
	}
	names, offsets, data := arrays[0], arrays[1], arrays[2]
	if offsets.n != names.n+1 {
		return nil, fmt.Errorf("%d embedded files have %d offsets, want one more than files", names.n, offsets.n)
	}
	offset := func(i int) uint64 { return binary.LittleEndian.Uint64(offsets.body[8*i:]) }
	if offset(0) != 0 || offset(names.n) != uint64(data.n) {
		return nil, fmt.Errorf("embedded file offsets span %d to %d, want 0 to %d", offset(0), offset(names.n), data.n)
	}
	nameReader := reader{raw: names.body}
	for i := range names.n {
		name, err := nameReader.str()
		if err != nil {
			return nil, err
		}
		if _, dup := files[name]; dup {
			return nil, fmt.Errorf("duplicate embedded file %q", name)
		}
		start, end := offset(i), offset(i+1)
		if start > end || end > uint64(data.n) {
			return nil, fmt.Errorf("embedded file %q has bad offsets %d to %d", name, start, end)
		}
		files[name] = slices.Clip(data.body[start:end])
	}
	return files, nil
}

// value is a metadata value whose encoding has been validated. The payload
// stays in body, so a large array costs nothing until it is used.
type value struct {
	typ  uint32
	elem uint32 // element type of an array
	n    int    // number of array elements
	body []byte // the value itself, or the array elements without the header
}

func stringKV(kvs map[string]value, key string) (string, error) {
	v, ok := kvs[key]
	if !ok {
		return "", nil
	}
	if v.typ != valString {
		return "", fmt.Errorf("%s has value type %d, want string", key, v.typ)
	}
	r := reader{raw: v.body}
	return r.str()
}

type arrayKey struct {
	key  string
	elem uint32 // required element type
}

// arrayKVs looks up arrays that only make sense together. It returns nil if the
// file has none of them; having just some is an error.
func arrayKVs(kvs map[string]value, keys ...arrayKey) ([]value, error) {
	if !slices.ContainsFunc(keys, func(k arrayKey) bool { _, ok := kvs[k.key]; return ok }) {
		return nil, nil
	}
	vals := make([]value, len(keys))
	for i, k := range keys {
		v, ok := kvs[k.key]
		if !ok {
			return nil, fmt.Errorf("metadata %s is missing", k.key)
		}
		if v.typ != valArray || v.elem != k.elem {
			return nil, fmt.Errorf("metadata %s is not an array of value type %d", k.key, k.elem)
		}
		vals[i] = v
	}
	return vals, nil
}

var errTruncated = errors.New("unexpected end of data")

// reader consumes raw front to back, checking every length against what is left.
type reader struct {
	raw []byte
	pos int
}

func (r *reader) take(n uint64) ([]byte, error) {
	if n > uint64(len(r.raw)-r.pos) {
		return nil, errTruncated
	}
	b := r.raw[r.pos:][:n]
	r.pos += int(n)
	return b, nil
}

func (r *reader) u32() (uint32, error) {
	b, err := r.take(4)
	if err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint32(b), nil
}

func (r *reader) u64() (uint64, error) {
	b, err := r.take(8)
	if err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(b), nil
}

func (r *reader) strBytes() ([]byte, error) {
	n, err := r.u64()
	if err != nil {
		return nil, err
	}
	return r.take(n)
}

func (r *reader) str() (string, error) {
	b, err := r.strBytes()
	return string(b), err
}

// value reads one value of the given type, depth being the number of arrays
// around it.
func (r *reader) value(typ uint32, depth int) (value, error) {
	v := value{typ: typ}
	start := r.pos
	switch {
	case typ >= uint32(len(valSize)):
		return v, fmt.Errorf("unknown value type %d", typ)
	case typ == valString:
		if _, err := r.strBytes(); err != nil {
			return v, err
		}
	case typ == valArray:
		if depth == maxArrayDepth {
			return v, fmt.Errorf("arrays nested more than %d deep", maxArrayDepth)
		}
		elem, err := r.u32()
		if err != nil {
			return v, err
		}
		if elem >= uint32(len(valSize)) {
			return v, fmt.Errorf("unknown array element type %d", elem)
		}
		n, err := r.u64()
		if err != nil {
			return v, err
		}
		// Every element takes at least a byte, so this also bounds n*size.
		if n > uint64(len(r.raw)-r.pos) {
			return v, errTruncated
		}
		v.elem, v.n = elem, int(n)
		start = r.pos
		if size := valSize[elem]; size > 0 {
			if _, err := r.take(n * uint64(size)); err != nil {
				return v, err
			}
		} else {
			for range n {
				if _, err := r.value(elem, depth+1); err != nil {
					return v, err
				}
			}
		}
	default:
		if _, err := r.take(uint64(valSize[typ])); err != nil {
			return v, err
		}
	}
	v.body = r.raw[start:r.pos]
	return v, nil
}
