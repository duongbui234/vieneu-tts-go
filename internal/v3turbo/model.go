// Package v3turbo is the VieNeu-TTS v3 Turbo model: phonemes and a voice to
// frames of 16 codes each, which package moss turns into speech. It follows the
// official Python package (see NOTICE) and reads its GGUF files.
package v3turbo

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/duongbui234/vieneu-tts-go/internal/gguf"
	"github.com/duongbui234/vieneu-tts-go/internal/kernels"
)

// GenerateOptions has the settings of a generation. DefaultGenerateOptions has
// the usual ones.
type GenerateOptions struct {
	// The codes are drawn at random after dividing the logits by Temperature, or
	// are the most likely ones if it is 0 or less.
	Temperature float32
	// Only the TopK most likely codes can come, and of these only the first ones
	// that together have the probability TopP. 0 or less allows all.
	TopP float32
	// RepetitionPenalty makes the codes of the last RepWindow frames less
	// likely, or those of all frames if RepWindow is 0 or less. A penalty of 1, or
	// of 0 or less, does nothing.
	RepetitionPenalty float32
	TopK, RepWindow   int
	MaxFrames         int // 300 if 0 or less
	Seed              uint64
	// EmotionID is the token of an emotion to put in front of the text, or 0 for
	// none.
	EmotionID int32
	StyleID   int32 // the token of a style, or 0 for the model's default
}

const (
	defaultMaxFrames = 300
	// maxTries is how often GenerateFrames tries to get a take of a plausible
	// length.
	maxTries = 3
)

// DefaultGenerateOptions returns the defaults of the official package.
func DefaultGenerateOptions() GenerateOptions {
	return GenerateOptions{
		Temperature: 0.8, TopP: 0.95, RepetitionPenalty: 1.2, TopK: 25, RepWindow: 64, MaxFrames: defaultMaxFrames,
	}
}

// Prompt is what to say, and the voice to say it with.
type Prompt struct {
	TextTokens []int32     // from Tokenizer.Encode of the phonemes
	RefCodes   [][16]int32 // frames of a sample of the voice, optional
	SpeakerEmb []float32   // the embedding of the voice, 192 values
}

// Model generates speech codes. It works on one call at a time, and any number
// of goroutines can use it.
type Model struct {
	cfg      *config
	tok      *Tokenizer
	pool     *kernels.Pool
	text     embedding
	audio    [numCodebooks]embedding
	speaker  speakerProjection
	backbone *transformer
	acoustic *acoustic
	sampler  *sampler

	// busy is full while a call uses what follows and the caches above.
	busy               chan struct{}
	x                  []float32 // input of a transformer
	anchor             []float32 // the voice, added to each input of the backbone
	hidden             []float32 // the backbone's last output
	promptEnd          []float32 // what hidden is after the prompt
	textLogits, logits []float32
	frames             [][numCodebooks]int32
}

// speakerProjection turns the embedding of a voice into the anchor.
type speakerProjection struct {
	weight                 matrix
	bias, normGain, offset []float32
}

// Load reads the model from a model file, which may be freed afterwards. The
// model computes on pool, which can be nil and must stay open.
func Load(g *gguf.File, pool *kernels.Pool) (*Model, error) {
	m, err := loadModel(g, pool)
	if err != nil {
		return nil, fmt.Errorf("v3turbo: %w", err)
	}
	return m, nil
}

func loadModel(g *gguf.File, pool *kernels.Pool) (*Model, error) {
	cfg, err := parseConfig(g, pool.Threads())
	if err != nil {
		return nil, err
	}
	raw, ok := g.EmbeddedFiles[tokenizerFile]
	if !ok {
		return nil, fmt.Errorf("the model file embeds no %s", tokenizerFile)
	}
	tok, err := loadTokenizer(raw)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", tokenizerFile, err)
	}
	if n := tok.VocabSize(); n > cfg.TextVocabSize {
		return nil, fmt.Errorf("%s: text_vocab_size is %d, but the tokenizer has %d tokens", configFile, cfg.TextVocabSize, n)
	}
	for name := range g.Tensors {
		if strings.Contains(name, "_lm_head") {
			return nil, fmt.Errorf("tensor %q: output layers that are not the embeddings are not supported", name)
		}
	}
	l := &loader{file: g}
	d := cfg.HiddenSize
	m := &Model{
		cfg: cfg, tok: tok, pool: pool,
		text: l.embedding("text_embeddings", cfg.TextVocabSize, d),
		speaker: speakerProjection{
			weight:   l.matrix(cfg.SpeakerEmbeddingDim, part{"xvec_proj.0", d}),
			bias:     l.values("xvec_proj.0.bias", d),
			normGain: l.values("xvec_proj.1.weight", d),
			offset:   l.values("xvec_proj.1.bias", d),
		},
		backbone: l.transformer("semantic_backbone", cfg.backbone(), &backboneNames, pool),
		acoustic: l.acoustic(cfg.acoustic(), pool),
	}
	for i := range m.audio {
		m.audio[i] = l.embedding(fmt.Sprintf("audio_embeddings.%d", i), cfg.AudioVocabSize, d)
	}
	if l.err != nil {
		return nil, l.err
	}
	m.sampler = newSampler(cfg.AudioVocabSize)
	m.busy = make(chan struct{}, 1)
	m.x = make([]float32, maxBatch*d)
	m.anchor, m.hidden, m.promptEnd = make([]float32, d), make([]float32, d), make([]float32, d)
	m.textLogits, m.logits = make([]float32, cfg.TextVocabSize), make([]float32, cfg.AudioVocabSize)
	m.frames = make([][numCodebooks]int32, 0, cfg.MaxPositionEmbeddings)
	return m, nil
}

// Room returns how many frames the model can generate at most after a prompt with so
// many tokens and frames of the voice. If it is 0 or less, the prompt is too long.
func (m *Model) Room(textTokens, refFrames int) int {
	return m.cfg.MaxPositionEmbeddings - fixedRows - textTokens - refFrames
}

// fixedRows is how many rows a prompt has besides the text and the voice: the style
// and two markers.
const fixedRows = 3

// AudioVocabSize returns how many codes each codebook of a frame has.
func (m *Model) AudioVocabSize() int { return m.cfg.AudioVocabSize }

// SpeakerEmbeddingDim returns how many values Prompt.SpeakerEmb has.
func (m *Model) SpeakerEmbeddingDim() int { return m.cfg.SpeakerEmbeddingDim }

// Tokenizer returns the tokenizer for Prompt.TextTokens.
func (m *Model) Tokenizer() *Tokenizer { return m.tok }

// PrefillAndFirstLogits returns the logits that begin the first frame: one for
// each text token, which decide whether the speech ends, and one for each code
// of codebook 0. Of the options only StyleID and EmotionID matter.
func (m *Model) PrefillAndFirstLogits(p Prompt, opts GenerateOptions) (semanticLogits []float32, acousticSlot0Logits []float32, err error) {
	if _, err := m.start(context.Background(), p, opts); err != nil {
		return nil, nil, err
	}
	defer m.release()
	m.firstLogits()
	return slices.Clone(m.textLogits), slices.Clone(m.logits), nil
}

// GenerateFrames returns the frames of a whole text. If the model ends a take
// sooner than the text can end, or has not ended it when the text must be over,
// GenerateFrames tries again with other random numbers, up to two times, and
// returns the first take without such a fault, or else the longest one: a short
// one lacks words for sure. A take that MaxFrames or the positions of the model
// cut before that has no such fault. With a Temperature of 0 another take would
// be the same, so that there is only one.
//
// The frames depend only on the arguments. When ctx is done, GenerateFrames
// returns its error before the next frame.
func (m *Model) GenerateFrames(ctx context.Context, p Prompt, opts GenerateOptions) ([][16]int32, error) {
	s, err := m.start(ctx, p, opts)
	if err != nil {
		return nil, err
	}
	defer m.release()
	tries := maxTries
	if !(opts.Temperature > 0) {
		tries = 1
	}
	var best choice
	for try := 0; try < tries && !best.done(); try++ {
		frames, ended, err := m.take(ctx, s, try, 0, nil)
		if err != nil {
			return nil, err
		}
		best.offer(frames, s.plausible(len(frames), ended))
	}
	return best.frames, nil
}

// GenerateFramesStream passes each frame of a text to onFrame before it computes
// the next one. As it cannot take back a frame, it does not try again like
// GenerateFrames, but ignores an end of the speech that comes too early. With a
// Temperature of 0 it does not ignore it, but follows the model exactly.
//
// An error of onFrame ends the generation and is returned as it is. onFrame must
// not use the model, which would wait for itself.
func (m *Model) GenerateFramesStream(ctx context.Context, p Prompt, opts GenerateOptions, onFrame func(frame [16]int32) error) error {
	s, err := m.start(ctx, p, opts)
	if err != nil {
		return err
	}
	defer m.release()
	minFrames := s.minFrames
	if !(opts.Temperature > 0) {
		minFrames = 0
	}
	_, _, err = m.take(ctx, s, 0, minFrames, onFrame)
	return err
}

// choice is the best take so far.
type choice struct {
	frames [][numCodebooks]int32
	good   bool
}

func (c *choice) done() bool { return c.good }

// offer keeps a copy of a take if it is better. good tells that it is plausible.
func (c *choice) offer(frames [][numCodebooks]int32, good bool) {
	if good || len(frames) > len(c.frames) {
		*c = choice{append(c.frames[:0], frames...), good}
	}
}

// session is a prompt that the model has read.
type session struct {
	opts                 GenerateOptions
	rows                 int // of the prompt
	minFrames, maxFrames int
	textLimit            bool // whether maxFrames is the most that the text can take
}

// plausible reports whether a take can be the whole text, or as much of it as
// the caller and the model allow. ended tells that the model ended it, rather
// than maxFrames.
func (s *session) plausible(frames int, ended bool) bool {
	if ended {
		return frames >= s.minFrames
	}
	return !s.textLimit
}

// start waits for the model and reads the prompt. Unless it fails, the caller
// must release the model.
func (m *Model) start(ctx context.Context, p Prompt, opts GenerateOptions) (*session, error) {
	// The caller may change these while the call waits or runs.
	p.RefCodes, p.SpeakerEmb = slices.Clone(p.RefCodes), slices.Clone(p.SpeakerEmb)
	rows, err := m.promptRows(p, opts)
	if err != nil {
		return nil, fmt.Errorf("v3turbo: %w", err)
	}
	s := &session{opts: opts, rows: len(rows), maxFrames: opts.MaxFrames}
	if s.maxFrames <= 0 {
		s.maxFrames = defaultMaxFrames
	}
	phonemes := m.tok.decode(p.TextTokens)
	if opts.EmotionID != 0 {
		phonemes = m.tok.decode([]int32{opts.EmotionID}) + phonemes
	}
	textMax := maxExpectedFrames(phonemes)
	s.maxFrames = min(s.maxFrames, textMax, m.backbone.maxPos-len(rows))
	s.textLimit = s.maxFrames == textMax
	s.minFrames = min(minExpectedFrames(phonemes), s.maxFrames)

	if err := ctx.Err(); err != nil {
		return nil, err
	}
	select {
	case m.busy <- struct{}{}:
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	started := false
	defer func() { // also after a panic
		if !started {
			m.release()
		}
	}()
	m.setAnchor(p.SpeakerEmb)
	if err := m.prefill(ctx, rows, maxBatch); err != nil {
		return nil, err
	}
	copy(m.promptEnd, m.hidden)
	started = true
	return s, nil
}

func (m *Model) release() { <-m.busy }

// take generates frames after the prompt until the model ends the speech, but
// not before minFrames, or until there are s.maxFrames. The frames are valid
// until the next take.
func (m *Model) take(ctx context.Context, s *session, try, minFrames int, onFrame func([numCodebooks]int32) error) (frames [][numCodebooks]int32, ended bool, err error) {
	m.backbone.pos = s.rows
	copy(m.hidden, m.promptEnd)
	m.sampler.reset(s.opts, try)
	frames = m.frames[:0]
	for {
		if err := ctx.Err(); err != nil {
			return nil, false, err
		}
		codes, end := m.frame(frames)
		frames = append(frames, codes)
		if onFrame != nil {
			if err := onFrame(codes); err != nil {
				return nil, false, err
			}
		}
		n := len(frames)
		if end && n >= minFrames {
			return frames, true, nil
		}
		if n == s.maxFrames {
			return frames, false, nil
		}
		x := m.x[:m.backbone.dim]
		m.embed(x, row{m.cfg.SpeechStart, &frames[n-1]})
		copy(m.hidden, m.backbone.forward(x, 1))
	}
}

// row is an input of the backbone: a text token and, for audio, a frame.
type row struct {
	token int32
	codes *[numCodebooks]int32 // or nil
}

func (m *Model) embed(dst []float32, r row) {
	copy(dst, m.anchor)
	kernels.Axpy(dst, m.text.row(r.token), 1)
	if r.codes != nil {
		for i, c := range r.codes {
			kernels.Axpy(dst, m.audio[i].row(c), 1)
		}
	}
}

// prefill puts the rows of a prompt through the backbone, batch at a time, and
// sets m.hidden.
func (m *Model) prefill(ctx context.Context, rows []row, batch int) error {
	d := m.backbone.dim
	m.backbone.pos = 0
	for len(rows) > 0 {
		if err := ctx.Err(); err != nil {
			return err
		}
		n := min(batch, len(rows))
		x := m.x[:n*d]
		for i, r := range rows[:n] {
			m.embed(x[i*d:][:d], r)
		}
		if rows = rows[n:]; len(rows) > 0 {
			m.backbone.forward(x, 0)
		} else {
			copy(m.hidden, m.backbone.forward(x, 1))
		}
	}
	return nil
}

// setAnchor projects the embedding of a voice.
func (m *Model) setAnchor(speaker []float32) {
	p := &m.speaker
	p.weight.mul(m.pool, speaker, 1, m.anchor)
	kernels.Axpy(m.anchor, p.bias, 1)
	kernels.LayerNorm(m.anchor, m.anchor, p.normGain, p.offset, 1e-5)
}

// promptRows checks a prompt and returns its rows: the style, the text between
// its two markers, and the sample of the voice.
func (m *Model) promptRows(p Prompt, opts GenerateOptions) ([]row, error) {
	c := m.cfg
	style := opts.StyleID
	switch {
	case style == 0:
		style = c.DefaultStyle
	case !slices.Contains(c.styles, style):
		return nil, fmt.Errorf("StyleID %d is not the token of a style", style)
	}
	if opts.EmotionID != 0 && !slices.Contains(c.emotions, opts.EmotionID) {
		return nil, fmt.Errorf("EmotionID %d is not the token of an emotion", opts.EmotionID)
	}
	if len(p.TextTokens) == 0 {
		return nil, errors.New("the prompt has no text")
	}
	size := fixedRows + len(p.TextTokens) + len(p.RefCodes)
	if opts.EmotionID != 0 {
		size++
	}
	if size+1 > c.MaxPositionEmbeddings {
		return nil, fmt.Errorf("the prompt has %d rows for the text and the voice, and the model takes at most %d with one of speech",
			size, c.MaxPositionEmbeddings)
	}
	if n := len(p.SpeakerEmb); n != c.SpeakerEmbeddingDim {
		return nil, fmt.Errorf("the speaker embedding has %d values, want %d", n, c.SpeakerEmbeddingDim)
	}
	zero := true
	for i, v := range p.SpeakerEmb {
		if v-v != 0 {
			return nil, fmt.Errorf("the speaker embedding has the value %v at index %d", v, i)
		}
		zero = zero && v == 0
	}
	if zero {
		return nil, errors.New("the speaker embedding has only zeros")
	}

	rows := make([]row, 0, size)
	rows = append(rows, row{token: style}, row{token: c.TextPromptStart})
	if opts.EmotionID != 0 {
		rows = append(rows, row{token: opts.EmotionID})
	}
	for i, id := range p.TextTokens {
		if id < 0 || int(id) >= c.TextVocabSize {
			return nil, fmt.Errorf("text token %d is %d, want 0 to %d", i, id, c.TextVocabSize-1)
		}
		rows = append(rows, row{token: id})
	}
	rows = append(rows, row{token: c.TextPromptEnd})
	for i := range p.RefCodes {
		for j, v := range p.RefCodes[i] {
			if v < 0 || int(v) >= c.AudioVocabSize {
				return nil, fmt.Errorf("code %d of frame %d of the voice is %d, want 0 to %d", j, i, v, c.AudioVocabSize-1)
			}
		}
		rows = append(rows, row{c.AudioRefSlot, &p.RefCodes[i]})
	}
	return rows, nil
}
