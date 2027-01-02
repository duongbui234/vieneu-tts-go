// Package vieneu turns Vietnamese text into 48 kHz speech with the model VieNeu-TTS v3
// Turbo, in pure Go: no cgo, no other programs, and no network unless asked for. It can
// speak with the voices that come with the model, and clone a voice from a short clip.
// It is an unofficial port: the authors of VieNeu-TTS have no part in it.
//
// The model files have to be on the disk. [Download] gets them once, and after that:
//
//	engine, err := vieneu.Open(ctx, vieneu.Options{})
//	if err != nil {
//		return err
//	}
//	defer engine.Close()
//	speech, err := engine.Synthesize(ctx, vieneu.Request{Text: "Xin chào các bạn."})
//	if err != nil {
//		return err
//	}
//	return speech.WriteWAV(file)
//
// # Build flags
//
// Go only uses the vector instructions of the processor, without which the engine is
// too slow to keep up with speech, in a build with these settings:
//
//	CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go build    # x86-64
//	CGO_ENABLED=0 GOEXPERIMENT=simd go build               # ARM64, such as Apple silicon
//
// Without GOEXPERIMENT=simd, or GOAMD64=v3 on x86-64, [Open] logs a warning, or fails if
// [Options].RequireSIMD is set. A program built with GOAMD64=v3 does not start on a
// processor without AVX2, which is one from before about 2013. CGO_ENABLED=0 is not for the
// speed: the program then does not need the C library of the system, which Go may otherwise
// use to look up the names of hosts.
//
// # Text
//
// Numbers, dates, units, abbreviations and English words in a text are read as a
// Vietnamese speaker would say them. Each line is a paragraph, with a pause after it. But
// a line of fewer than about 20 characters, such as a title or an entry of a list, is
// read together with the line before or after it, as if both were one paragraph. A line
// of dots, stars or the like makes a pause longer, unless such a short line is read
// together with what is on the other side of it. The cues [cười], [thở dài] and
// [hắng giọng] laugh, sigh and clear the throat.
//
// The words in <en>…</en> are read as English: "nút <en>go</en>". Each sentence needs tags
// of its own, because a text is cut between sentences, and a tag that has lost the other
// one is read aloud. Letters of other scripts, such as Cyrillic or Chinese, and full-width
// or ornamental ones, such as ａ and 𝐀, are skipped. All this is as in the original.
package vieneu

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"time"

	"github.com/duongbui234/vieneu-tts-go/internal/assets"
	"github.com/duongbui234/vieneu-tts-go/internal/audio"
	"github.com/duongbui234/vieneu-tts-go/internal/kernels"
)

const sampleRate = 48_000

// Errors to look for with [errors.Is].
var (
	// ErrAssetMissing means that a model file is not on the disk. The message of the
	// error names it.
	ErrAssetMissing error = &assets.ErrAssetMissing{}
	// ErrSIMDRequired means that [Options].RequireSIMD is set in a build without vector
	// instructions.
	ErrSIMDRequired = errors.New("vieneu: this build has no SIMD kernels")
	// ErrInvalidInput means that an engine was given something that cannot work: a text
	// with nothing to say, a number out of its range, more than one voice, a clip that is
	// not a WAV file it can read or has too little sound, or an unusable voice or name for
	// one. The message of the error says which. An unknown voice is ErrUnknownVoice.
	ErrInvalidInput = errors.New("vieneu: invalid input")
	// ErrUnknownVoice means that there is no voice with the name.
	ErrUnknownVoice = errors.New("vieneu: unknown voice")
	// ErrClosed means that the engine has been closed.
	ErrClosed = errors.New("vieneu: the engine is closed")
)

// invalidInput makes an error ErrInvalidInput without a change of its text.
type invalidInput struct{ error }

func (e invalidInput) Is(target error) bool { return target == ErrInvalidInput }
func (e invalidInput) Unwrap() error        { return e.error }

// SIMDEnabled reports whether this build uses the vector instructions of the processor.
// Without them the engine is many times slower.
func SIMDEnabled() bool { return kernels.SIMDEnabled() }

// KernelBackend names the kind of compute kernels in this build, such as
// "amd64-avx2-archsimd" or "scalar".
func KernelBackend() string { return kernels.KernelBackend() }

// Options say where the model files are and how to run them. The zero value is fine.
type Options struct {
	// Home is the directory of the model files. If it is empty, that is $VIENEU_HOME, or
	// else $XDG_CACHE_HOME/vieneu-tts-go, or else ~/.cache/vieneu-tts-go, on all systems.
	//
	// The voices that SaveVoice stores are there too, in custom-voices, so that they are
	// lost if the cache is emptied. Only one program at a time should save or delete
	// voices in a Home.
	Home string
	// ModelVariant is "q8_0", which is also meant by "", or "bf16", which is larger,
	// slower and closer to the original weights.
	ModelVariant string

	// These replace single files, and the directory with the preset voices, of Home.
	ModelPath, VoicesDir, SpeakerEncoderPath string
	// DictPath is a file to take the sounds of words from: the sea_g2p.bin of sea-g2p. It
	// is not needed, as the engine has a dictionary of its own.
	DictPath string

	// Threads is the number of threads to compute with. If it is 0 or less, the engine
	// chooses, and takes 8 at most.
	Threads int

	// AutoDownload lets Open get missing model files from the internet, and CloneVoice
	// the file that only it needs. Logger gets a line for each file when its download
	// starts. Otherwise the engine never uses the network.
	AutoDownload bool

	// AllowScalar silences the warning of a build without SIMD kernels, and RequireSIMD
	// makes Open fail there with ErrSIMDRequired. See the build flags above.
	AllowScalar, RequireSIMD bool

	// Logger gets the warnings of the engine, and what AutoDownload does, but none of the
	// texts. If it is nil, that is slog.Default().
	Logger *slog.Logger
}

// Request is a text and how to say it. Only Text is required.
type Request struct {
	// Text can have any length. See the package documentation for what it may contain.
	Text string

	// At most one of these sets the voice. Without any, it is the preset voice
	// "xuan_vinh".
	//
	// Voice is the name of a preset or saved voice, as in ListVoices. CustomVoice is one
	// from CloneVoice. RefAudioWAV is a clip to clone for this request only, as
	// CloneVoice does it; for more than one request it is cheaper to call CloneVoice once.
	// The cloning and the speech take a turn each, so that other calls can go in between.
	Voice       string
	CustomVoice *Voice
	RefAudioWAV []byte

	// Speed is from 0.5, which is half as fast, to 2, without a change of pitch. 0 means
	// 1.
	Speed float64

	// Seed makes the speech repeatable: the same request with the same seed gives the
	// same audio in the same build on the same machine. A stream can differ in the
	// rounding of its samples, and from what Synthesize returns. With 0, each call
	// sounds a little different.
	Seed uint64

	// Temperature, TopP and TopK shape how much the speech varies. 0 means what the
	// authors of the model chose: 0.8, 0.95 and 25. A negative Temperature always takes
	// the most likely sound, whatever the seed. TopP is at most 1.
	Temperature, TopP float32
	TopK              int
}

// Audio is mono audio. Samples are in [-1, 1], but may go a little over it.
type Audio struct {
	Samples    []float32
	SampleRate int // in Hz, which is 48000
}

// WriteWAV writes the audio as a WAV file with 16 bits for each sample.
func (a *Audio) WriteWAV(w io.Writer) error {
	return audio.WriteWAV16(w, a.Samples, a.SampleRate)
}

// PCM16LE returns the samples as signed 16-bit integers in little-endian order.
func (a *Audio) PCM16LE() []byte { return audio.EncodePCM16LE(nil, a.Samples) }

// Duration returns how long the audio plays. It is 0 without a SampleRate.
func (a *Audio) Duration() time.Duration {
	if a.SampleRate <= 0 {
		return 0
	}
	return time.Duration(float64(len(a.Samples)) / float64(a.SampleRate) * float64(time.Second))
}

// Chunk is the next piece of a stream of mono audio.
type Chunk struct {
	Samples    []float32 // the receiver may keep and change them
	SampleRate int       // in Hz, which is 48000
	Index      int       // counts from 0
	// Final is set in the last chunk only. That one has few samples or none, unless the
	// speech is so short and silent that it is the only chunk.
	Final bool
}

// Voice is what the engine knows of a voice: a sample of it in the codes of the model,
// and numbers that describe it.
type Voice struct {
	Name       string      // empty if it comes from CloneVoice
	RefCodes   [][16]int32 // up to 125 frames of 80 ms, with codes from 0 to 1023
	SpeakerEmb []float32   // 192 values
	Custom     bool        // whether it is not a preset voice
}

// VoiceInfo is an entry of ListVoices.
type VoiceInfo struct {
	Name   string
	Custom bool // whether it was stored by SaveVoice, and is not a preset voice
}

// DownloadOptions say what to download. The zero value is fine for speech with the
// preset voices, which takes about 190 MB.
type DownloadOptions struct {
	Home, ModelVariant string // as in Options
	// IncludeSpeakerEncoder adds the file that CloneVoice needs, of 28 MB.
	IncludeSpeakerEncoder bool
	// Progress, if set, is called with the name of a file, how many of its bytes are
	// there, and its size: with 0 bytes when its download starts, and then from time to
	// time.
	Progress func(name string, done, total int64)
}

// Download gets the model files from Hugging Face. It checks what is there
// already, and gets only what is missing or damaged. The files are fixed versions, whose
// checksums are part of this package. It fails if the server sends nothing for a minute.
func Download(ctx context.Context, opts DownloadOptions) error {
	return assets.Download(ctx, assets.DownloadOptions(opts))
}
