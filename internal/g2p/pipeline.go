package g2p

import (
	"strings"
	"unicode"
)

// This file follows vieneu_utils/phonemize_text.py of VieNeu-TTS 3.9.2
// (https://github.com/pnnbao97/VieNeu-TTS, Apache-2.0): what the model gets for a
// text that may have cues for laughing and sighing in it.

// A Pipeline turns text into phonemes. It is safe for concurrent use, except Close.
type Pipeline struct{ dict *Dict } // nil after Close

// NewPipeline opens the dictionary of sea-g2p v0.13.1, which is sea_g2p.bin, and makes
// everything ready, so that the first text is not read slower than the next ones.
func NewPipeline(dictPath string) (*Pipeline, error) {
	dict, err := OpenDict(dictPath)
	if err != nil {
		return nil, err
	}
	prepare()
	return &Pipeline{dict}, nil
}

// Close lets go of the dictionary. Normalize and Phonemize panic after that, and Close
// itself does nothing.
func (p *Pipeline) Close() error {
	if p.dict == nil {
		return nil
	}
	err := p.dict.Close()
	p.dict = nil
	return err
}

// open returns the dictionary. Without it a text would still become phonemes, but
// nonsense, as all words would be unknown.
func (p *Pipeline) open() *Dict {
	if p.dict == nil {
		panic("g2p: the Pipeline is used after Close")
	}
	return p.dict
}

var (
	// A cue, or anything else in brackets, or a cue as the model knows it.
	reCue = lazy(`(\[[^\]]+\]|<\|emotion_\d+\|>)`)

	// cues are the tokens of the model, by what is in the brackets.
	cues = map[string]string{
		"chuckle": "<|emotion_1|>", "cười": "<|emotion_1|>", "cuoi": "<|emotion_1|>",
		"sigh": "<|emotion_2|>", "thở dài": "<|emotion_2|>", "tho dai": "<|emotion_2|>",
		"clear throat": "<|emotion_3|>", "hắng giọng": "<|emotion_3|>", "hang giong": "<|emotion_3|>",
	}
)

func hasCues(text string) bool {
	return strings.Contains(text, "[") || strings.Contains(text, "<|emotion_")
}

// A fragment of a text is a cue, something else in brackets, or what is in between.
type fragment struct {
	text  string
	token string // of a cue
	other bool   // in brackets, but no cue
}

func fragments(text string) []fragment {
	var out []fragment
	last := 0
	reCue().each(text, func(c *captures) bool {
		out = append(out, fragment{text: text[last:c.start(0)]})
		last = c.end(0)
		cue := c.text(0)
		token := cue
		if cue[0] == '[' {
			token = cues[toLower(strings.TrimFunc(cue[1:len(cue)-1], isPythonSpace))]
		}
		out = append(out, fragment{cue, token, token == ""})
		return true
	})
	return append(out, fragment{text: text[last:]})
}

// isPythonSpace is Python's str.isspace, which also takes four control characters.
func isPythonSpace(r rune) bool { return unicode.IsSpace(r) || 0x1c <= r && r <= 0x1f }

// Normalize writes text in the words that a Vietnamese speaker would say, in lower
// case: "25°C" is "hai mươi lăm độ xê". Parts to be read in English are in <en>..</en>.
// Cues are kept as tokens of the model: "[cười]" is "<|emotion_1|>". As in VieNeu-TTS,
// a text with anything in brackets is normalized in parts, and what is in brackets
// stays as it is if it is no cue.
func (p *Pipeline) Normalize(text string) string {
	dict := p.open()
	text = strings.ToValidUTF8(text, "\ufffd")
	if !hasCues(text) {
		return normalize(text, dict, false)
	}
	var parts []string
	for _, f := range fragments(text) {
		part := f.token
		if f.other {
			part = f.text
		} else if part == "" {
			part = normalize(f.text, dict, false)
		}
		if part != "" {
			parts = append(parts, part)
		}
	}
	return strings.Join(parts, " ")
}

// Phonemize returns the phonemes of text, as the model was trained on them: cues are
// kept as tokens with a space before them, and the end is that of PuncNorm.
func (p *Pipeline) Phonemize(text string) string {
	dict := p.open()
	text = strings.ToValidUTF8(text, "\ufffd")
	if !hasCues(text) {
		return dict.phonemes(normalize(text, dict, true))
	}
	var b strings.Builder
	for _, f := range fragments(text) {
		part := f.token
		if part == "" {
			part = dict.phonemes(normalize(f.text, dict, false))
		}
		if part == "" {
			continue
		}
		// A mark after a cue belongs to it.
		if first, _ := nextRune(part, 0); b.Len() > 0 && !strings.ContainsRune(".,!?;:…)]}\"'’”", first) {
			b.WriteByte(' ')
		}
		b.WriteString(part)
	}
	return PuncNorm(b.String())
}
