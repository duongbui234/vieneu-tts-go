// Package audio reads and writes WAV files and holds the signal processing
// around the models: resampling, silence trimming, the filterbank of the
// speaker encoder and pitch-preserving speed changes. Samples are mono
// float32, with full scale at 1.
//
// In the hot loops, products are converted explicitly, as in float64(a*b) + c,
// which forbids the compiler to fuse them into multiply-add instructions. That
// keeps the results of different processors close, but not identical: ARM64 may
// still fuse elsewhere, and math functions may round differently. It also
// matters for speed with
// GOAMD64=v3 GOEXPERIMENT=simd: loops that mix fused and ordinary scalar
// instructions were measured 5 to 50 times slower there, unless asynchronous
// preemption was off. The likely cause is that resuming a preempted goroutine
// leaves the upper halves of the AVX registers in use.
package audio

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
)

// Sample rates this package accepts.
const (
	minSampleRate = 8000
	maxSampleRate = 384000
)

// CheckSampleRate fails on sample rates that this package does not accept.
func CheckSampleRate(rate int) error {
	if rate < minSampleRate || rate > maxSampleRate {
		return fmt.Errorf("sample rate %d Hz is outside %d to %d", rate, minSampleRate, maxSampleRate)
	}
	return nil
}

// WAVE format tags.
const (
	tagPCM        = 1
	tagFloat      = 3
	tagExtensible = 0xFFFE
)

// extensibleGUID is the part of a WAVE_FORMAT_EXTENSIBLE sub-format GUID that
// follows the format tag.
const extensibleGUID = "\x00\x00\x00\x00\x10\x00\x80\x00\x00\xAA\x00\x38\x9B\x71"

// wavFormat holds the fields of a fmt chunk that decoding needs.
type wavFormat struct {
	tag, channels, bits int
	sampleRate          int
}

// ReadWAV reads a RIFF/WAVE stream with 16-bit PCM or 32-bit float samples and
// averages its channels. The samples it returns are in [-1, 1]: float files may
// overshoot a little, which is clamped after the averaging, but a stored sample
// beyond ±8 is an error, since the file then uses another scale.
//
// Input is treated as untrusted: memory use follows the bytes that are really
// there, not the sizes that the headers claim. Streamed files, whose data size
// is unknown, are read to the end. A data chunk that is cut short is accepted
// up to its last complete frame, so a file with less than one frame gives no
// samples and a nil error.
func ReadWAV(r io.Reader) (samples []float32, sampleRate int, err error) {
	samples, sampleRate, err = readWAV(r)
	if err != nil {
		return nil, 0, fmt.Errorf("audio: read WAV: %w", err)
	}
	return samples, sampleRate, nil
}

func readWAV(r io.Reader) ([]float32, int, error) {
	var riff [12]byte
	if _, err := io.ReadFull(r, riff[:]); err != nil {
		return nil, 0, truncated("RIFF header", err)
	}
	if string(riff[:4]) != "RIFF" || string(riff[8:]) != "WAVE" {
		return nil, 0, fmt.Errorf("not a RIFF/WAVE file: starts with %q", riff[:])
	}
	var format *wavFormat
	for {
		var head [8]byte
		if _, err := io.ReadFull(r, head[:]); err == io.EOF {
			return nil, 0, errors.New("no data chunk")
		} else if err != nil {
			return nil, 0, truncated("chunk header", err)
		}
		id, size := string(head[:4]), int64(binary.LittleEndian.Uint32(head[4:]))
		if id == "data" {
			if format == nil {
				return nil, 0, errors.New("data chunk before the fmt chunk")
			}
			if size < math.MaxUint32 { // the maximum stands for an unknown size
				r = io.LimitReader(r, size)
			}
			samples, err := format.decode(r)
			return samples, format.sampleRate, err
		}
		skip := size + size%2 // chunks are padded to an even size
		if id == "fmt " {
			body := make([]byte, min(size, 40)) // nothing we need lies beyond
			if _, err := io.ReadFull(r, body); err != nil {
				return nil, 0, truncated("fmt chunk", err)
			}
			skip -= int64(len(body))
			var err error
			if format, err = parseFormat(body); err != nil {
				return nil, 0, err
			}
		}
		if _, err := io.CopyN(io.Discard, r, skip); err != nil {
			return nil, 0, truncated(fmt.Sprintf("%q chunk", id), err)
		}
	}
}

// truncated reports err, met while reading what, as a truncation if the input
// simply ended.
func truncated(what string, err error) error {
	if err == io.EOF || err == io.ErrUnexpectedEOF {
		return fmt.Errorf("truncated %s: %w", what, io.ErrUnexpectedEOF)
	}
	return fmt.Errorf("%s: %w", what, err)
}

func parseFormat(b []byte) (*wavFormat, error) {
	if len(b) < 16 {
		return nil, fmt.Errorf("fmt chunk has %d bytes, want at least 16", len(b))
	}
	f := &wavFormat{
		tag:        int(binary.LittleEndian.Uint16(b)),
		channels:   int(binary.LittleEndian.Uint16(b[2:])),
		sampleRate: int(min(binary.LittleEndian.Uint32(b[4:]), math.MaxInt32)),
		bits:       int(binary.LittleEndian.Uint16(b[14:])),
	}
	if f.tag == tagExtensible {
		if len(b) < 40 || string(b[26:40]) != extensibleGUID {
			return nil, unsupported("an extensible format without a known sub-format")
		}
		f.tag = int(binary.LittleEndian.Uint16(b[24:]))
	}
	if !(f.tag == tagPCM && f.bits == 16 || f.tag == tagFloat && f.bits == 32) {
		return nil, unsupported(fmt.Sprintf("%d-bit %s", f.bits, tagName(f.tag)))
	}
	if f.channels == 0 {
		return nil, errors.New("fmt chunk has no channels")
	}
	return f, CheckSampleRate(f.sampleRate)
}

func unsupported(found string) error {
	return fmt.Errorf("unsupported sample format: found %s, want 16-bit PCM or 32-bit IEEE float", found)
}

func tagName(tag int) string {
	switch tag {
	case tagPCM:
		return "PCM"
	case tagFloat:
		return "IEEE float"
	case 2, 0x11:
		return "ADPCM"
	case 6:
		return "A-law"
	case 7:
		return "mu-law"
	case 0x55:
		return "MP3"
	}
	return fmt.Sprintf("format 0x%04X", tag)
}

// maxStoredFloat is the largest float sample that still counts as an overshoot
// of full scale, at 18 dB.
const maxStoredFloat = 8

// decode reads frames until r ends and drops an incomplete last one.
func (f *wavFormat) decode(r io.Reader) ([]float32, error) {
	frame := f.channels * f.bits / 8
	scale := float64(f.channels)
	if f.tag == tagPCM {
		scale *= 32768
	}
	buf := make([]byte, max(1, 32<<10/frame)*frame)
	var out []float32
	for {
		n, err := io.ReadFull(r, buf)
		for b := buf[:n]; len(b) >= frame; b = b[frame:] {
			var sum float64
			if f.tag == tagPCM {
				for c := 0; c < frame; c += 2 {
					sum += float64(int16(binary.LittleEndian.Uint16(b[c:])))
				}
			} else {
				for c := 0; c < frame; c += 4 {
					v := float64(math.Float32frombits(binary.LittleEndian.Uint32(b[c:])))
					if math.IsNaN(v) || math.IsInf(v, 0) {
						return nil, fmt.Errorf("sample %d is not a finite number", len(out))
					}
					if math.Abs(v) > maxStoredFloat {
						return nil, fmt.Errorf("sample %d is %g: float samples are not scaled to [-1, 1]", len(out), v)
					}
					sum += v
				}
			}
			out = append(out, float32(min(max(sum/scale, -1), 1)))
		}
		if err == io.EOF || err == io.ErrUnexpectedEOF {
			return out, nil
		}
		if err != nil {
			return nil, fmt.Errorf("data chunk: %w", err)
		}
	}
}

// WriteWAV16 writes samples as a mono 16-bit PCM WAV file, with the rounding
// of EncodePCM16LE.
func WriteWAV16(w io.Writer, samples []float32, sampleRate int) error {
	buf, err := wavHeader(len(samples), sampleRate)
	if err != nil {
		return fmt.Errorf("audio: write WAV: %w", err)
	}
	// Encode in blocks, so that a long recording is not held twice.
	const block = 16 << 10
	for {
		n := min(block, len(samples))
		buf = EncodePCM16LE(buf, samples[:n])
		if _, err := w.Write(buf); err != nil {
			return fmt.Errorf("audio: write WAV: %w", err)
		}
		if samples = samples[n:]; len(samples) == 0 {
			return nil
		}
		buf = buf[:0]
	}
}

// wavHeader returns everything before the samples of a mono 16-bit file.
func wavHeader(n, sampleRate int) ([]byte, error) {
	if err := CheckSampleRate(sampleRate); err != nil {
		return nil, err
	}
	const rest = 36 // what the RIFF size counts besides the samples
	if uint64(n) > (math.MaxUint32-rest)/2 {
		return nil, fmt.Errorf("%d samples do not fit the 4 GiB limit", n)
	}
	le := binary.LittleEndian
	b := le.AppendUint32([]byte("RIFF"), uint32(rest+2*n))
	b = le.AppendUint32(append(b, "WAVEfmt "...), 16)
	b = le.AppendUint16(b, tagPCM)
	b = le.AppendUint16(b, 1) // channels
	b = le.AppendUint32(b, uint32(sampleRate))
	b = le.AppendUint32(b, uint32(2*sampleRate)) // bytes per second
	b = le.AppendUint16(b, 2)                    // bytes per frame
	b = le.AppendUint16(b, 16)                   // bits per sample
	return le.AppendUint32(append(b, "data"...), uint32(2*n)), nil
}

// EncodePCM16LE appends samples to dst as little-endian 16-bit PCM. Samples
// are clamped to [-1, 1] and scaled by 32767. NaN becomes 0.
func EncodePCM16LE(dst []byte, samples []float32) []byte {
	for _, x := range samples {
		var v int16
		if x == x {
			v = int16(math.Round(float64(min(max(x, -1), 1) * 32767)))
		}
		dst = binary.LittleEndian.AppendUint16(dst, uint16(v))
	}
	return dst
}
