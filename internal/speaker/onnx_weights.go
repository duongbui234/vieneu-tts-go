package speaker

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"math/bits"
	"slices"
)

// This file reads what the encoder needs of an ONNX file, which is a protobuf
// message. The names and numbers of the fields are those of onnx.proto. Input is
// treated as untrusted: memory use follows its size.

// Wire types of protobuf. The others are groups, which ONNX does not use.
const (
	wireVarint  = 0
	wireFixed64 = 1
	wireBytes   = 2
	wireFixed32 = 5
)

const (
	onnxFloat = 1 // TensorProto.DataType.FLOAT
	maxDims   = 8 // far more than a weight needs
	maxInputs = 5 // of a BatchNormalization, which has the most of the nodes that matter
)

// tensor is a float32 tensor that does not alias the file.
type tensor struct {
	dims []int
	data []float32
}

// node is an operator of the graph.
type node struct {
	op     string
	inputs []string // the first maxInputs
	value  []byte   // the TensorProto of a Constant, aliasing the file
}

// parseONNXInitializers returns the weights that a model file stores, by name.
// It accepts only finite float32 values.
func parseONNXInitializers(raw []byte) (map[string]tensor, error) {
	tensors := map[string]tensor{}
	err := eachInGraph(raw, 5, func(body []byte) error { // GraphProto.initializer
		name, t, err := parseTensor(body)
		if err != nil {
			return err
		}
		if _, dup := tensors[name]; dup {
			return fmt.Errorf("duplicate tensor %q", name)
		}
		tensors[name] = t
		return nil
	})
	if err != nil {
		return nil, fmt.Errorf("onnx: %w", err)
	}
	return tensors, nil
}

// parseONNXNodes returns the nodes of the graph by the name of their first output.
func parseONNXNodes(raw []byte) (map[string]node, error) {
	nodes := map[string]node{}
	err := eachInGraph(raw, 1, func(body []byte) error { // GraphProto.node
		var n node
		output := ""
		err := eachField(body, func(f field) error {
			switch f.num {
			case 1:
				if len(n.inputs) < maxInputs {
					n.inputs = append(n.inputs, string(f.body))
				}
				return f.want(wireBytes)
			case 2:
				if output == "" {
					output = string(f.body)
				}
				return f.want(wireBytes)
			case 4:
				n.op = string(f.body)
				return f.want(wireBytes)
			case 5: // attribute
				if err := f.want(wireBytes); err != nil {
					return err
				}
				return eachField(f.body, func(f field) error {
					if f.num != 5 { // AttributeProto.t
						return nil
					}
					n.value = f.body
					return f.want(wireBytes)
				})
			}
			return nil
		})
		if err != nil {
			return err
		}
		if _, dup := nodes[output]; dup {
			return fmt.Errorf("two nodes compute %q", output)
		}
		nodes[output] = n
		return nil
	})
	if err != nil {
		return nil, fmt.Errorf("onnx: %w", err)
	}
	return nodes, nil
}

// eachInGraph calls fn for each message in a field of the model's graph.
func eachInGraph(raw []byte, num uint64, fn func(body []byte) error) error {
	var graph []byte
	found := false
	err := eachField(raw, func(f field) error {
		if f.num != 7 { // ModelProto.graph
			return nil
		}
		if found {
			return errors.New("more than one graph")
		}
		graph, found = f.body, true
		return f.want(wireBytes)
	})
	if err != nil {
		return err
	}
	if !found {
		return errors.New("no graph")
	}
	return eachField(graph, func(f field) error {
		if f.num != num {
			return nil
		}
		if err := f.want(wireBytes); err != nil {
			return err
		}
		return fn(f.body)
	})
}

// parseTensor reads a TensorProto.
func parseTensor(body []byte) (name string, t tensor, err error) {
	var dataType uint64
	var rawData, floats []byte // both little-endian
	addDim := func(d uint64) error {
		if len(t.dims) == maxDims {
			return fmt.Errorf("more than %d dimensions", maxDims)
		}
		if d > math.MaxInt32 { // int can have 32 bits
			return fmt.Errorf("invalid dimension %d", int64(d))
		}
		t.dims = append(t.dims, int(d))
		return nil
	}
	err = eachField(body, func(f field) error {
		switch f.num {
		case 1: // dims, packed or not
			if f.wire != wireBytes {
				if err := f.want(wireVarint); err != nil {
					return err
				}
				return addDim(f.n)
			}
			for b := f.body; len(b) > 0; {
				d, size, err := uvarint(b)
				if err == nil {
					err = addDim(d)
				}
				if err != nil {
					return err
				}
				b = b[size:]
			}
		case 2:
			dataType = f.n
			return f.want(wireVarint)
		case 4: // float_data, packed or not
			if f.wire != wireBytes {
				floats = binary.LittleEndian.AppendUint32(floats, uint32(f.n))
				return f.want(wireFixed32)
			}
			floats = append(floats, f.body...)
		case 8:
			name = string(f.body)
			return f.want(wireBytes)
		case 9:
			rawData = f.body
			return f.want(wireBytes)
		case 13: // external_data
			return errors.New("external data is not supported")
		case 14: // data_location, 0 being this file
			if f.n != 0 {
				return errors.New("external data is not supported")
			}
			return f.want(wireVarint)
		}
		return nil
	})
	if err == nil {
		t.data, err = decodeFloats(t.dims, dataType, rawData, floats)
	}
	if err != nil {
		return "", tensor{}, fmt.Errorf("tensor %q: %w", name, err)
	}
	return name, t, nil
}

func decodeFloats(dims []int, dataType uint64, rawData, floats []byte) ([]float32, error) {
	if dataType != onnxFloat {
		return nil, fmt.Errorf("data type %d, want %d (float32)", dataType, onnxFloat)
	}
	if len(rawData) > 0 && len(floats) > 0 {
		return nil, errors.New("both raw_data and float_data")
	}
	if len(rawData) == 0 {
		rawData = floats
	}
	size := uint64(4)
	for _, d := range dims {
		hi, lo := bits.Mul64(size, uint64(d))
		if d < 1 || hi != 0 {
			return nil, fmt.Errorf("invalid shape %v", dims)
		}
		size = lo
	}
	if size != uint64(len(rawData)) {
		return nil, fmt.Errorf("%d bytes of data for shape %v", len(rawData), dims)
	}
	data := make([]float32, len(rawData)/4)
	for i := range data {
		v := math.Float32frombits(binary.LittleEndian.Uint32(rawData[4*i:]))
		if v-v != 0 {
			return nil, fmt.Errorf("value %v at index %d", v, i)
		}
		data[i] = v
	}
	return data, nil
}

// field is one field of a protobuf message.
type field struct {
	num  uint64
	wire int
	n    uint64 // the number, if it is one
	body []byte // the bytes of wireBytes
}

// want fails if the field has another wire type.
func (f *field) want(wire int) error {
	if f.wire != wire {
		return fmt.Errorf("field %d has wire type %d, want %d", f.num, f.wire, wire)
	}
	return nil
}

var errTruncated = errors.New("unexpected end of data")

// eachField calls fn for each field of a message, in order.
func eachField(raw []byte, fn func(f field) error) error {
	for len(raw) > 0 {
		tag, size, err := uvarint(raw)
		if err != nil {
			return err
		}
		raw = raw[size:]
		f := field{num: tag >> 3, wire: int(tag & 7)}
		if f.num == 0 {
			return errors.New("invalid field number 0")
		}
		size = 0
		switch f.wire {
		case wireVarint:
			if f.n, size, err = uvarint(raw); err != nil {
				return err
			}
		case wireFixed64:
			if size = 8; len(raw) >= size {
				f.n = binary.LittleEndian.Uint64(raw)
			}
		case wireFixed32:
			if size = 4; len(raw) >= size {
				f.n = uint64(binary.LittleEndian.Uint32(raw))
			}
		case wireBytes:
			n, prefix, err := uvarint(raw)
			if err != nil {
				return err
			}
			if raw = raw[prefix:]; n > uint64(len(raw)) {
				return errTruncated
			}
			size = int(n)
			f.body = slices.Clip(raw[:size])
		default:
			return fmt.Errorf("field %d has the unsupported wire type %d", f.num, f.wire)
		}
		if size > len(raw) {
			return errTruncated
		}
		raw = raw[size:]
		if err := fn(f); err != nil {
			return err
		}
	}
	return nil
}

// uvarint reads the number at the start of b, which takes size bytes.
func uvarint(b []byte) (v uint64, size int, err error) {
	v, size = binary.Uvarint(b)
	switch {
	case size == 0:
		return 0, 0, errTruncated
	case size < 0:
		return 0, 0, errors.New("a varint does not fit 64 bits")
	}
	return v, size, nil
}
