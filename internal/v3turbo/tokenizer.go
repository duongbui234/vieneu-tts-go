package v3turbo

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"
)

// Tokenizer is the byte-level BPE tokenizer of the model. It does not change
// after LoadTokenizer.
type Tokenizer struct {
	ids    map[string]int32 // the vocabulary, with the added tokens
	tokens []string         // by id: the text that a token stands for
	bytes  [256]int32       // the token of each byte
	merges map[[2]int32]merge
	added  [256][]addedToken // by first byte, longest first
}

// merge is what becomes of a pair of tokens. Pairs of a lower rank go first.
type merge struct{ rank, id int32 }

// addedToken is a token that the text contains literally, such as <|emotion_0|>.
type addedToken struct {
	ID         int64  `json:"id"`
	Content    string `json:"content"`
	SingleWord bool   `json:"single_word"`
	LStrip     bool   `json:"lstrip"`
	RStrip     bool   `json:"rstrip"`
	Normalized bool   `json:"normalized"`
}

// splitPattern is the regular expression by which the text is split before BPE.
// pieceLen implements it, because Go's package regexp has no lookahead.
const splitPattern = `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`

// tokenizerJSON is the part of a tokenizer.json that matters, with the names of
// the tokenizers library.
type tokenizerJSON struct {
	Normalizer *struct {
		Type string `json:"type"`
	} `json:"normalizer"`
	PreTokenizer struct {
		Type  string `json:"type"`
		Parts []struct {
			Type    string `json:"type"`
			Pattern struct{ Regex string }
			// Of a split, and then of the change to bytes.
			Behavior       string `json:"behavior"`
			Invert         bool   `json:"invert"`
			AddPrefixSpace bool   `json:"add_prefix_space"`
			UseRegex       bool   `json:"use_regex"`
		} `json:"pretokenizers"`
	} `json:"pre_tokenizer"`
	AddedTokens []addedToken `json:"added_tokens"`
	Model       struct {
		Type         string            `json:"type"`
		Dropout      *float64          `json:"dropout"`
		ByteFallback bool              `json:"byte_fallback"`
		IgnoreMerges bool              `json:"ignore_merges"`
		Prefix       string            `json:"continuing_subword_prefix"`
		Suffix       string            `json:"end_of_word_suffix"`
		Vocab        map[string]int64  `json:"vocab"`
		Merges       []json.RawMessage `json:"merges"`
	} `json:"model"`
}

// LoadTokenizer reads the tokenizer.json of the model, in the format of the
// tokenizers library.
func LoadTokenizer(tokenizerJSON []byte) (*Tokenizer, error) {
	t, err := loadTokenizer(tokenizerJSON)
	if err != nil {
		return nil, fmt.Errorf("v3turbo: %s: %w", tokenizerFile, err)
	}
	return t, nil
}

func loadTokenizer(raw []byte) (*Tokenizer, error) {
	var f tokenizerJSON
	if err := json.Unmarshal(raw, &f); err != nil {
		return nil, err
	}
	if err := f.check(); err != nil {
		return nil, err
	}
	t := &Tokenizer{ids: map[string]int32{}, merges: map[[2]int32]merge{}}
	size := int64(0)
	for name, id := range f.Model.Vocab {
		if id < 0 || id >= maxSize {
			return nil, fmt.Errorf("token %q has the id %d", name, id)
		}
		t.ids[name] = int32(id)
		size = max(size, id+1)
	}
	for _, a := range f.AddedTokens {
		if a.Content == "" || a.ID < 0 || a.ID >= maxSize {
			return nil, fmt.Errorf("added token %q has the id %d", a.Content, a.ID)
		}
		if id, ok := t.ids[a.Content]; ok && int64(id) != a.ID {
			return nil, fmt.Errorf("added token %q has the id %d, but %d in the vocabulary", a.Content, a.ID, id)
		}
		t.ids[a.Content] = int32(a.ID)
		size = max(size, a.ID+1)
		list := &t.added[a.Content[0]]
		*list = append(*list, a)
	}
	for i := range t.added {
		slices.SortFunc(t.added[i], func(a, b addedToken) int { return len(b.Content) - len(a.Content) })
	}

	t.tokens = make([]string, size)
	used := make([]bool, size)
	byteOf := map[rune]byte{}
	for b := range 256 {
		byteOf[byteRune(byte(b))] = byte(b)
	}
	for name, id := range t.ids {
		if used[id] {
			return nil, fmt.Errorf("two tokens have the id %d", id)
		}
		used[id] = true
		if slices.ContainsFunc(t.added[firstByte(name)], func(a addedToken) bool { return a.Content == name }) {
			t.tokens[id] = name
			continue
		}
		var text []byte
		for _, r := range name {
			b, ok := byteOf[r]
			if !ok {
				return nil, fmt.Errorf("token %q has the character %q, which stands for no byte", name, r)
			}
			text = append(text, b)
		}
		t.tokens[id] = string(text)
	}
	for b := range t.bytes {
		id, ok := t.ids[string(byteRune(byte(b)))]
		if !ok {
			return nil, fmt.Errorf("the vocabulary has no token for the byte %#02x", b)
		}
		t.bytes[b] = id
	}
	for rank, raw := range f.Model.Merges {
		pair, id, err := t.parseMerge(raw)
		if err == nil {
			if _, dup := t.merges[pair]; dup {
				err = errors.New("is there twice")
			}
		}
		if err != nil {
			return nil, fmt.Errorf("merge %d: %w", rank, err)
		}
		t.merges[pair] = merge{int32(rank), id}
	}
	return t, nil
}

func firstByte(s string) byte {
	if s == "" {
		return 0
	}
	return s[0]
}

// check accepts only what this file implements.
func (f *tokenizerJSON) check() error {
	pre := f.PreTokenizer
	ok := pre.Type == "Sequence" && len(pre.Parts) == 2
	if ok {
		split, toBytes := pre.Parts[0], pre.Parts[1]
		ok = split.Type == "Split" && split.Pattern.Regex == splitPattern && split.Behavior == "Isolated" && !split.Invert &&
			toBytes.Type == "ByteLevel" && !toBytes.AddPrefixSpace && !toBytes.UseRegex
	}
	m := f.Model
	switch {
	case !ok:
		return errors.New("this pre_tokenizer is not supported")
	case f.Normalizer != nil && f.Normalizer.Type != "NFC":
		return fmt.Errorf("normalizer %q is not supported", f.Normalizer.Type)
	case m.Type != "BPE":
		return fmt.Errorf("model type %q is not supported", m.Type)
	case m.Dropout != nil && *m.Dropout != 0:
		return errors.New("dropout is not supported")
	case m.ByteFallback:
		return errors.New("byte_fallback is not supported")
	case m.IgnoreMerges:
		return errors.New("ignore_merges is not supported")
	case m.Prefix != "" || m.Suffix != "":
		return errors.New("continuing_subword_prefix and end_of_word_suffix are not supported")
	}
	for _, a := range f.AddedTokens {
		if a.SingleWord || a.LStrip || a.RStrip || a.Normalized {
			return fmt.Errorf("added token %q has an option that is not supported", a.Content)
		}
	}
	return nil
}

// parseMerge reads a merge, which is ["a", "b"] or "a b".
func (t *Tokenizer) parseMerge(raw json.RawMessage) (pair [2]int32, id int32, err error) {
	var parts []string
	if bytes.HasPrefix(raw, []byte(`"`)) {
		var s string
		if err := json.Unmarshal(raw, &s); err != nil {
			return pair, 0, err
		}
		parts = strings.Split(s, " ")
	} else if err := json.Unmarshal(raw, &parts); err != nil {
		return pair, 0, err
	}
	if len(parts) != 2 {
		return pair, 0, fmt.Errorf("%s is not a pair of tokens", raw)
	}
	for i, name := range []string{parts[0], parts[1], parts[0] + parts[1]} {
		v, ok := t.ids[name]
		if !ok {
			return pair, 0, fmt.Errorf("%q is not in the vocabulary", name)
		}
		if i < 2 {
			pair[i] = v
		} else {
			id = v
		}
	}
	return pair, id, nil
}

// byteRune returns the character that stands for a byte in the vocabulary, as
// GPT-2 has it: itself if it is printable, or else the next one from U+0100 on.
func byteRune(b byte) rune {
	switch {
	case b <= ' ':
		return 0x100 + rune(b)
	case b >= 0x7f && b <= 0xa0:
		return 0x121 + rune(b) - 0x7f
	case b == 0xad:
		return 0x143
	}
	return rune(b)
}

// VocabSize returns the number of ids, 419.
func (t *Tokenizer) VocabSize() int { return len(t.tokens) }

// TokenID returns the id of a token with the spelling of the vocabulary, such as
// <|bos|>, or Ġa for " a".
func (t *Tokenizer) TokenID(tok string) (int32, bool) {
	id, ok := t.ids[tok]
	return id, ok
}

// Encode returns the tokens of a text, which should be in Unicode's NFC form:
// the original tokenizer brings it there, and this one does not.
func (t *Tokenizer) Encode(text string) []int32 {
	var out []int32
	start := 0 // of the text before the next added token
	for i := 0; i < len(text); {
		at := slices.IndexFunc(t.added[text[i]], func(a addedToken) bool { return strings.HasPrefix(text[i:], a.Content) })
		if at < 0 {
			i++
			continue
		}
		a := t.added[text[i]][at]
		out = append(t.encodeWords(out, text[start:i]), int32(a.ID))
		i += len(a.Content)
		start = i
	}
	return t.encodeWords(out, text[start:])
}

func (t *Tokenizer) encodeWords(out []int32, text string) []int32 {
	for len(text) > 0 {
		n := pieceLen(text)
		start := len(out)
		for _, b := range []byte(text[:n]) {
			out = append(out, t.bytes[b])
		}
		out = out[:start+t.mergeAll(out[start:])]
		text = text[n:]
	}
	return out
}

// mergeAll applies the merges to the tokens of a piece, in the order of their
// ranks, and returns the number of tokens left.
func (t *Tokenizer) mergeAll(ids []int32) int {
	for {
		var pair [2]int32
		best := merge{rank: -1}
		for i := range len(ids) - 1 {
			p := [2]int32{ids[i], ids[i+1]}
			if m, ok := t.merges[p]; ok && (best.rank < 0 || m.rank < best.rank) {
				pair, best = p, m
			}
		}
		if best.rank < 0 {
			return len(ids)
		}
		// All places at once: what comes of a merge has only later ones.
		n := 0
		for i := 0; i < len(ids); i++ {
			ids[n] = ids[i]
			if i+1 < len(ids) && ids[i] == pair[0] && ids[i+1] == pair[1] {
				ids[n] = best.id
				i++
			}
			n++
		}
		ids = ids[:n]
	}
}

// pieceLen returns the length of the first match of splitPattern in s, which
// starts there, as the pattern matches any text.
func pieceLen(s string) int {
	isLetter, isNumber := unicode.IsLetter, unicode.IsNumber
	isSymbol := func(r rune) bool { return !unicode.IsSpace(r) && !isLetter(r) && !isNumber(r) }
	isNewline := func(r rune) bool { return r == '\r' || r == '\n' }

	first, n := utf8.DecodeRuneInString(s)
	if first == '\'' {
		_, n1 := utf8.DecodeRuneInString(s[n:])
		_, n2 := utf8.DecodeRuneInString(s[n+n1:])
		one, two := s[n:][:n1], s[n:][:n1+n2]
		for _, c := range []string{"s", "t", "re", "ve", "m", "ll", "d"} {
			if strings.EqualFold(c, one) {
				return n + len(one)
			}
			if strings.EqualFold(c, two) {
				return n + len(two)
			}
		}
	}
	if isNumber(first) {
		return n
	}
	if letters := prefixLen(s[n:], isLetter); isLetter(first) || letters > 0 && !isNewline(first) {
		return n + letters
	}
	space := 0
	if first == ' ' {
		space = 1
	}
	if symbols := prefixLen(s[space:], isSymbol); symbols > 0 {
		n = space + symbols
		return n + prefixLen(s[n:], isNewline)
	}
	spaces := s[:prefixLen(s, unicode.IsSpace)]
	if i := strings.LastIndexAny(spaces, "\r\n"); i >= 0 {
		return i + 1
	}
	_, last := utf8.DecodeLastRuneInString(spaces)
	if len(spaces) < len(s) && len(spaces) > last {
		return len(spaces) - last // the last one goes with what follows
	}
	return len(spaces)
}

// prefixLen returns the length of the longest prefix whose runes all are of a
// kind.
func prefixLen(s string, is func(rune) bool) int {
	for i, r := range s {
		if !is(r) {
			return i
		}
	}
	return len(s)
}

// decode returns the text that Encode made the tokens from. It skips ids that
// are not in the vocabulary.
func (t *Tokenizer) decode(ids []int32) string {
	var b strings.Builder
	for _, id := range ids {
		if id >= 0 && int(id) < len(t.tokens) {
			b.WriteString(t.tokens[id])
		}
	}
	return b.String()
}
