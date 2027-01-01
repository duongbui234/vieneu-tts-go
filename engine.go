package vieneu

import (
	"bytes"
	"cmp"
	"context"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"math/rand/v2"
	"runtime"
	"runtime/debug"
	"slices"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/duongbui234/vieneu-tts-go/internal/assets"
	"github.com/duongbui234/vieneu-tts-go/internal/audio"
	"github.com/duongbui234/vieneu-tts-go/internal/g2p"
	"github.com/duongbui234/vieneu-tts-go/internal/gguf"
	"github.com/duongbui234/vieneu-tts-go/internal/kernels"
	"github.com/duongbui234/vieneu-tts-go/internal/moss"
	"github.com/duongbui234/vieneu-tts-go/internal/speaker"
	"github.com/duongbui234/vieneu-tts-go/internal/v3turbo"
)

// Engine speaks. It holds the model, which takes about 500 MB of memory, so a program
// needs only one. Any number of goroutines can use it: it works on one call at a time,
// and the others wait for their turn in the order in which they came.
type Engine struct {
	logger  *slog.Logger
	files   assets.ResolveOptions
	voices  voiceStore
	pool    *kernels.Pool
	text    *g2p.Pipeline
	model   *v3turbo.Model
	codec   *moss.Codec
	decoder *moss.StreamDecoder // for the call whose turn it is

	// turn is full while a call computes, and loading while one loads encoder. They are
	// channels so that a call that waits for them can be cancelled.
	turn, loading chan struct{}
	encoder       voiceEncoder // nil until a voice is cloned
	loadEncoder   func(ctx context.Context) (voiceEncoder, error)

	mu      sync.Mutex
	closed  bool
	calls   sync.WaitGroup  // those that use the engine
	closing context.Context // done when they have to stop
	stop    context.CancelFunc
	free    func() error
}

// voiceEncoder is a *speaker.Encoder outside of tests.
type voiceEncoder interface {
	Extract(samples []float32, rate int) ([]float32, error)
}

// Open loads the model, which takes a second or so. The caller must close the engine.
func Open(ctx context.Context, opts Options) (*Engine, error) {
	logger := opts.Logger
	if logger == nil {
		logger = slog.Default()
	}
	if err := checkSIMD(kernels.SIMDEnabled(), runtime.GOARCH, opts, logger); err != nil {
		return nil, err
	}
	files := assets.ResolveOptions{
		Home: opts.Home, ModelVariant: opts.ModelVariant,
		ModelPath: opts.ModelPath, DictPath: opts.DictPath, VoicesDir: opts.VoicesDir, SpeakerEncoderPath: opts.SpeakerEncoderPath,
		AutoDownload: opts.AutoDownload,
		Progress: func(name string, done, total int64) {
			if done == 0 {
				logger.Info("vieneu: downloading", "file", name, "bytes", total)
			}
		},
	}
	paths, err := assets.Resolve(ctx, files)
	if err != nil {
		return nil, err
	}
	// The speaker encoder is looked for later, when the environment and the working
	// directory can be others.
	files.Home = paths.Home
	if files.SpeakerEncoderPath != "" {
		files.SpeakerEncoderPath = paths.SpeakerEncoderPath
	}
	e := &Engine{
		logger: logger, files: files,
		voices: voiceStore{presets: paths.VoicesDir, custom: paths.CustomVoicesDir},
		pool:   kernels.NewPool(opts.Threads),
		turn:   make(chan struct{}, 1), loading: make(chan struct{}, 1),
	}
	e.loadEncoder = e.loadSpeakerEncoder
	e.closing, e.stop = context.WithCancel(context.Background())
	e.free = sync.OnceValue(func() error {
		e.pool.Close()
		if e.text == nil {
			return nil
		}
		return e.text.Close()
	})

	// The dictionary takes as long as the model.
	var textErr error
	done := make(chan struct{})
	go func() {
		defer close(done)
		e.text, textErr = g2p.NewPipeline(paths.DictPath)
	}()
	modelErr := e.loadModel(paths.ModelPath)
	<-done
	err = ctx.Err()
	if failed := cmp.Or(modelErr, textErr); err == nil && failed != nil {
		err = fmt.Errorf("vieneu: open: %w", failed)
	}
	if err != nil {
		e.Close()
		return nil, err
	}
	return e, nil
}

// checkSIMD warns of a build without vector instructions, or refuses it.
func checkSIMD(enabled bool, arch string, opts Options, logger *slog.Logger) error {
	if enabled {
		return nil
	}
	fix := "there are none for " + arch
	switch arch {
	case "amd64":
		fix = "rebuild with GOAMD64=v3 GOEXPERIMENT=simd go build"
	case "arm64":
		fix = "rebuild with GOEXPERIMENT=simd go build"
	}
	if opts.RequireSIMD {
		return fmt.Errorf("%w; %s", ErrSIMDRequired, fix)
	}
	if !opts.AllowScalar {
		logger.Warn("vieneu: this build has no SIMD kernels, and speech will be many times slower; " + fix)
	}
	return nil
}

func (e *Engine) loadModel(path string) error {
	file, err := gguf.Load(path)
	if err != nil {
		return err
	}
	if e.model, err = v3turbo.Load(file, e.pool); err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	if e.codec, err = moss.Load(file, e.pool); err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	if err := checkModel(e.model, e.codec); err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	e.decoder = e.codec.NewStreamDecoder()
	// The models have copies of the weights in their own formats, and the file is large
	// enough to give its memory back at once.
	file = nil
	debug.FreeOSMemory()
	return nil
}

// checkModel refuses a file whose parts do not fit each other and the voices, such as
// that of another version of the model. Each package has only checked its own part.
func checkModel(model *v3turbo.Model, codec *moss.Codec) error {
	switch {
	case model.AudioVocabSize() != codebookSize:
		return fmt.Errorf("the model has %d audio codes, want %d", model.AudioVocabSize(), codebookSize)
	case codec.CodebookSize() != codebookSize:
		return fmt.Errorf("the codec has codebooks of %d, want %d", codec.CodebookSize(), codebookSize)
	case codec.DownsampleRate() != frameSamples:
		return fmt.Errorf("the codec has frames of %d samples, want %d", codec.DownsampleRate(), frameSamples)
	case model.SpeakerEmbeddingDim() != embeddingSize:
		return fmt.Errorf("the model takes voices of %d values, want %d", model.SpeakerEmbeddingDim(), embeddingSize)
	case model.Room(1, maxRefFrames) < 1:
		return fmt.Errorf("the model has too few positions for a voice of %d frames and a text", maxRefFrames)
	}
	return nil
}

// Close stops the calls that are running or waiting, which return ErrClosed, and frees
// the engine when they have. Only the first Close does something, and the methods
// return ErrClosed after it. It must not be called from a function that
// SynthesizeStream calls, for which it would wait.
func (e *Engine) Close() error {
	e.mu.Lock()
	e.closed = true
	e.mu.Unlock()
	e.stop()
	e.calls.Wait()
	return e.free()
}

// enter makes Close wait until e.calls.Done is called.
func (e *Engine) enter() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return ErrClosed
	}
	e.calls.Add(1)
	return nil
}

// call runs job with a context that Close cancels too.
func (e *Engine) call(ctx context.Context, job func(ctx context.Context) error) error {
	if err := e.enter(); err != nil {
		return err
	}
	defer e.calls.Done()
	if err := ctx.Err(); err != nil {
		return err
	}
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	defer context.AfterFunc(e.closing, func() { cancel(ErrClosed) })()
	err := job(ctx)
	if errors.Is(err, context.Canceled) && context.Cause(ctx) == ErrClosed {
		return ErrClosed
	}
	return err
}

// acquire waits until it can fill c, which has room for one.
func acquire(ctx context.Context, c chan struct{}) error {
	select {
	case c <- struct{}{}:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// Synthesize returns the speech for a whole text. For a text of more than a few words,
// SynthesizeStream lets one hear it much sooner. But only Synthesize tries again when
// the model stops too early or too late, which it sometimes does in a short text.
//
// If ctx is done, it returns the error of ctx within about 100 ms.
func (e *Engine) Synthesize(ctx context.Context, req Request) (*Audio, error) {
	speech := &Audio{SampleRate: sampleRate}
	err := e.synthesize(ctx, req, false, func(samples []float32, _ bool) error {
		speech.Samples = append(speech.Samples, samples...)
		return nil
	})
	if err != nil {
		return nil, err
	}
	return speech, nil
}

// SynthesizeStream passes the speech to onChunk while it is being made: first 0.3 s or
// so, and up to about a second at a time when it is ahead of a listener, or twice as much
// at half the speed. All mistakes in the request are found before the first chunk.
//
// onChunk runs on the goroutine of the caller, and the engine waits for it. An error
// from it ends the speech and is returned as it is. It must not use the engine, which
// would wait for itself.
//
// If ctx is done, SynthesizeStream returns the error of ctx within about 100 ms.
func (e *Engine) SynthesizeStream(ctx context.Context, req Request, onChunk func(Chunk) error) error {
	index := 0
	return e.synthesize(ctx, req, true, func(samples []float32, final bool) error {
		c := Chunk{Samples: samples, SampleRate: sampleRate, Index: index, Final: final}
		index++
		return onChunk(c)
	})
}

// synthesize passes the speech to emit in parts. The final one can be empty.
func (e *Engine) synthesize(ctx context.Context, req Request, stream bool, emit func(samples []float32, final bool) error) error {
	return e.call(ctx, func(ctx context.Context) error {
		opts, speed, err := req.settings()
		if err != nil {
			return err
		}
		passages, err := e.prepare(ctx, req.Text)
		if err != nil {
			return err
		}
		voice, err := e.voiceOf(ctx, &req)
		if err != nil {
			return err
		}
		scaler, err := audio.NewStreamTimeScaler(sampleRate, speed)
		if err != nil {
			return fmt.Errorf("vieneu: %w", err)
		}
		if err := acquire(ctx, e.turn); err != nil {
			return err
		}
		defer func() { <-e.turn }()

		s := &session{
			e: e, opts: opts, refCodes: voice.prompt(), speakerEmb: voice.SpeakerEmb,
			scaler: scaler, joiner: newJoiner(stream, speed), emit: emit,
		}
		for i, p := range passages {
			if err := s.speak(ctx, i, p, stream); err != nil {
				return err
			}
		}
		return emit(s.joiner.finish(), true)
	})
}

// settings checks the numbers of a request and fills in the defaults.
func (r *Request) settings() (opts v3turbo.GenerateOptions, speed float64, err error) {
	opts, speed = v3turbo.DefaultGenerateOptions(), cmp.Or(r.Speed, 1)
	opts.Temperature = cmp.Or(r.Temperature, opts.Temperature)
	opts.TopP = cmp.Or(r.TopP, opts.TopP)
	opts.TopK = cmp.Or(r.TopK, opts.TopK)
	for opts.Seed = r.Seed; opts.Seed == 0; {
		opts.Seed = rand.Uint64()
	}
	voices := 0
	for _, set := range []bool{r.Voice != "", r.CustomVoice != nil, r.RefAudioWAV != nil} {
		if set {
			voices++
		}
	}
	switch {
	case !(speed >= 0.5 && speed <= 2):
		err = fmt.Errorf("vieneu: Speed is %v, want 0.5 to 2", r.Speed)
	case r.Temperature-r.Temperature != 0: // not finite
		err = fmt.Errorf("vieneu: Temperature is %v", r.Temperature)
	case !(opts.TopP > 0 && opts.TopP <= 1):
		err = fmt.Errorf("vieneu: TopP is %v, want more than 0 and at most 1", r.TopP)
	case opts.TopK < 0:
		err = fmt.Errorf("vieneu: TopK is %d, want 0 or more", r.TopK)
	case voices > 1:
		err = errors.New("vieneu: a request can have only one of Voice, CustomVoice and RefAudioWAV")
	}
	if err != nil {
		err = invalidInput{err}
	}
	return opts, speed, err
}

// passage is a chunk of text as the model reads it.
type passage struct {
	tokens   []int32
	phonemes int // characters
	before   gap
}

// maxCuts is how often a part of a text can be cut again to fit the model. 10 times are
// enough for a word of 20,000 characters, as each cut leaves about half of it.
const maxCuts = 20

// prepare turns a text into passages that fit the model with any voice.
func (e *Engine) prepare(ctx context.Context, text string) ([]passage, error) {
	// Probe only: phonemes instead of a text.
	if ph, ok := strings.CutPrefix(text, "PHON:"); ok {
		return []passage{{e.model.Tokenizer().Encode(ph), utf8.RuneCountInString(ph), insideSentence}}, nil
	}
	chunks, err := splitText(ctx, text, e.text.Normalize)
	if err != nil {
		return nil, err
	}
	var passages []passage
	before := insideSentence
	var add func(c textChunk, cuts int) error
	add = func(c textChunk, cuts int) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		before = max(before, c.before)
		phonemes := e.text.Phonemize(c.text)
		if !speakable(phonemes) {
			return nil // and the next one gets the longer pause
		}
		p := passage{e.model.Tokenizer().Encode(phonemes), utf8.RuneCountInString(phonemes), before}
		if room := e.model.Room(len(p.tokens), maxRefFrames); room < p.likelyFrames() {
			parts := cutChunk(c)
			if cuts == maxCuts || parts == nil && room < 1 {
				return invalidInput{fmt.Errorf("vieneu: the model cannot read %d phonemes at once, and the text cannot be cut there", p.phonemes)}
			}
			if parts != nil {
				for _, part := range parts {
					if err := add(part, cuts+1); err != nil {
						return err
					}
				}
				return nil
			}
		}
		passages, before = append(passages, p), insideSentence
		return nil
	}
	for _, c := range chunks {
		if err := add(c, 0); err != nil {
			return nil, err
		}
	}
	if len(passages) == 0 {
		return nil, invalidInput{errors.New("vieneu: the text has nothing to say")}
	}
	return passages, nil
}

// likelyFrames is how many frames 99 of 100 passages need at most, by measurements of
// the authors of the model.
func (p *passage) likelyFrames() int { return p.phonemes * 11 / 10 }

// maxFrames returns where to stop the model. The official package stops it at 300
// frames, which are 24 s. That cuts off the end of a long passage with a slow voice.
func (p *passage) maxFrames(room int) int {
	return min(max(300, p.phonemes*3/2), room)
}

// voiceOf returns the voice of a request, which the caller may not change.
func (e *Engine) voiceOf(ctx context.Context, r *Request) (*Voice, error) {
	switch {
	case r.RefAudioWAV != nil:
		return e.clone(ctx, r.RefAudioWAV)
	case r.CustomVoice != nil:
		v := *r.CustomVoice
		v.RefCodes, v.SpeakerEmb = slices.Clone(v.RefCodes), slices.Clone(v.SpeakerEmb)
		if err := v.check(); err != nil {
			return nil, invalidInput{fmt.Errorf("vieneu: CustomVoice: %w", err)}
		}
		return &v, nil
	}
	return e.voices.load(cmp.Or(r.Voice, defaultVoice))
}

// decodeWindow is how many frames to decode at once. Larger windows are hardly faster,
// and during one the speech cannot be cancelled: with 4 threads it takes some 80 ms.
const decodeWindow = 12

// session is the work on a request during its turn.
type session struct {
	e          *Engine
	opts       v3turbo.GenerateOptions
	refCodes   [][16]int32
	speakerEmb []float32
	scaler     *audio.StreamTimeScaler
	joiner     *joiner
	emit       func(samples []float32, final bool) error

	started time.Time // when the first audio came
	emitted int       // samples
}

// speak says passage number i.
func (s *session) speak(ctx context.Context, i int, p passage, stream bool) error {
	s.joiner.begin(p.before)
	s.e.decoder.Reset()
	prompt := v3turbo.Prompt{TextTokens: p.tokens, RefCodes: s.refCodes, SpeakerEmb: s.speakerEmb}
	opts := s.opts
	opts.Seed = passageSeed(s.opts.Seed, i)
	opts.MaxFrames = p.maxFrames(s.e.model.Room(len(p.tokens), len(s.refCodes)))

	count := 0
	if stream {
		var window [][16]int32
		err := s.e.model.GenerateFramesStream(ctx, prompt, opts, func(frame [16]int32) error {
			count++
			if window = append(window, frame); len(window) < windowSize(s.lead()) {
				return nil
			}
			err := s.play(ctx, window)
			window = window[:0]
			return err
		})
		if err == nil {
			err = s.play(ctx, window)
		}
		if err != nil {
			return err
		}
	} else {
		frames, err := s.e.model.GenerateFrames(ctx, prompt, opts)
		if err == nil {
			err = s.play(ctx, frames)
		}
		if err != nil {
			return err
		}
		count = len(frames)
	}
	if count >= opts.MaxFrames {
		s.e.logger.Warn("vieneu: a passage may lack its end, as its speech reached the limit",
			"passage", i, "phonemes", p.phonemes, "frames", count)
	}
	if err := s.pass(s.joiner.push(s.scaler.Flush())); err != nil {
		return err
	}
	return s.pass(s.joiner.end())
}

// passageSeed gives each passage its own seed, so that equal ones do not sound alike.
func passageSeed(seed uint64, i int) uint64 { return rand.NewPCG(seed, uint64(i)).Uint64() }

// play decodes frames and passes on their audio.
func (s *session) play(ctx context.Context, frames [][16]int32) error {
	for window := range slices.Chunk(frames, decodeWindow) {
		if err := ctx.Err(); err != nil {
			return err
		}
		samples, err := s.e.decoder.DecodeChunk(window)
		if err != nil {
			return err
		}
		if err := s.pass(s.joiner.push(s.scaler.Push(samples))); err != nil {
			return err
		}
	}
	return nil
}

func (s *session) pass(samples []float32) error {
	if len(samples) == 0 {
		return nil
	}
	if s.emitted == 0 {
		s.started = time.Now()
	}
	s.emitted += len(samples)
	return s.emit(samples, false)
}

// lead returns how many seconds of audio are ahead of a listener who started with the
// first of it, or 0 before that.
func (s *session) lead() float64 {
	if s.emitted == 0 {
		return 0
	}
	return float64(s.emitted)/sampleRate - time.Since(s.started).Seconds()
}

// windowSize returns after how many frames to decode them. Small windows make the
// speech start early, and larger ones take less work for each frame, so that they grow
// with the lead. Up to the last one they are those of the official package.
func windowSize(lead float64) int {
	switch {
	case lead < 0.20:
		return 4
	case lead < 0.55:
		return 6
	case lead < 1.10:
		return 8
	}
	return decodeWindow
}

// minCloneSeconds is how much speech the authors of the model want for a voice.
const minCloneSeconds = 3

// CloneVoice makes a voice from a clip of it, which is a WAV file with 16-bit integers
// or 32-bit floats. From 3 to 8 seconds of clean speech of one person work best. The
// engine cuts a longer clip at a pause before 8 s, but describes the voice by up to 30 s
// of it. This takes less than a second, and ctx only counts before it and between its
// steps.
//
// The first call loads the file speaker_encoder.onnx, which Download only gets with
// IncludeSpeakerEncoder.
func (e *Engine) CloneVoice(ctx context.Context, wavData []byte) (*Voice, error) {
	var voice *Voice
	err := e.call(ctx, func(ctx context.Context) (err error) {
		voice, err = e.clone(ctx, wavData)
		return err
	})
	return voice, err
}

func (e *Engine) clone(ctx context.Context, wavData []byte) (*Voice, error) {
	samples, rate, err := audio.ReadWAV(bytes.NewReader(wavData))
	if err != nil {
		return nil, invalidInput{fmt.Errorf("vieneu: %w", err)}
	}
	encoder, err := e.voiceEncoder(ctx)
	if err != nil {
		return nil, err
	}
	if err := acquire(ctx, e.turn); err != nil {
		return nil, err
	}
	defer func() { <-e.turn }()
	emb, err := encoder.Extract(samples, rate)
	if err != nil {
		err = fmt.Errorf("vieneu: clone a voice: %w", err)
		if errors.Is(err, speaker.ErrTooLittleSound) {
			err = invalidInput{err}
		}
		return nil, err
	}
	if seconds := float64(len(audio.TrimSilence(samples, rate))) / float64(rate); seconds < minCloneSeconds {
		e.logger.Warn("vieneu: a clip with little speech may give a poor voice; 3 to 8 s are best",
			"seconds", math.Floor(seconds*10)/10)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	clip := audio.ResampleSinc(audio.TrimRefAudio(samples, rate, 8), rate, sampleRate)
	for i, v := range clip {
		clip[i] = min(max(v, -1), 1)
	}
	codes, err := e.codec.Encode(clip)
	if err != nil {
		return nil, fmt.Errorf("vieneu: clone a voice: %w", err)
	}
	return &Voice{RefCodes: codes, SpeakerEmb: emb, Custom: true}, nil
}

// voiceEncoder loads the speaker encoder if no call did so before.
func (e *Engine) voiceEncoder(ctx context.Context) (voiceEncoder, error) {
	if err := acquire(ctx, e.loading); err != nil {
		return nil, err
	}
	defer func() { <-e.loading }()
	if e.encoder == nil {
		encoder, err := e.loadEncoder(ctx)
		if err != nil {
			return nil, err
		}
		e.encoder = encoder
	}
	return e.encoder, nil
}

func (e *Engine) loadSpeakerEncoder(ctx context.Context) (voiceEncoder, error) {
	path, err := assets.ResolveSpeakerEncoder(ctx, e.files)
	if err != nil {
		return nil, err
	}
	encoder, err := speaker.LoadONNX(path, e.pool)
	if err != nil {
		return nil, fmt.Errorf("vieneu: %s: %w", path, err)
	}
	return encoder, nil
}

// SaveVoice stores a voice, such as one from CloneVoice, so that Request.Voice can name
// it from now on, also in other programs with the same Home. A saved voice with that
// name is replaced.
//
// A name has 1 to 64 letters from a to z, in upper or lower case, digits, _ and -. It
// cannot be that of a preset voice, nor differ from that of another voice in upper and
// lower case only.
//
// The voices are in Options.Home, which by default is in a cache: emptying that deletes
// them. Only one program at a time should save or delete voices in the same Home.
func (e *Engine) SaveVoice(name string, v *Voice) error {
	if err := e.enter(); err != nil {
		return err
	}
	defer e.calls.Done()
	return e.voices.save(name, v)
}

// DeleteVoice removes a voice that SaveVoice stored.
func (e *Engine) DeleteVoice(name string) error {
	if err := e.enter(); err != nil {
		return err
	}
	defer e.calls.Done()
	return e.voices.delete(name)
}

// ListVoices returns the preset voices and then the saved ones, each in alphabetical
// order. It leaves out what it cannot read.
func (e *Engine) ListVoices() ([]VoiceInfo, error) {
	if err := e.enter(); err != nil {
		return nil, err
	}
	defer e.calls.Done()
	return e.voices.list()
}
