package g2p

import (
	"slices"
	"strings"
)

// This file follows src/g2p/mod.rs: from the words that the normalizer has written to
// phonemes. Upstream's caches are left out, because a lookup takes a few µs at most.
//
// Many words are both Vietnamese and English ("go", "ban", "can"). Each such word, or
// a run of them, is read in the language of the nearest word that is only one of the
// two. See chooseLanguages.

var (
	reToken = lazy(`(?i)(<en>.*?</en>)|(\w+(?:['’]\w+)*)|([^\w\s])`)
	// What is between <en> and </en>.
	reMarkedToken = lazy(`(\w+(?:['’]\w+)*)|([^\w\s])`)
	reStripTag    = lazy(`(?i)</?en>`)

	straightQuotes = strings.NewReplacer("‘", "'", "’", "'")
)

type language uint8

const (
	noLanguage language = iota // a mark, not a word
	vietnamese
	english
	shared // both, until chooseLanguages
)

// A token is a word or a mark of a text.
type token struct {
	text string
	lang language
	// The readings of a known word. A word of one language has the same in both.
	known  bool
	vi, en string
	marked bool // as English, by the author or the normalizer
}

// plainReading drops the mark of English words from phonemes.
func plainReading(phonemes string) string {
	return strings.TrimSpace(strings.ReplaceAll(phonemes, "<en>", ""))
}

// phonemes reads a normalized text. It takes any text, but digits and most symbols
// have no reading here.
func (d *Dict) phonemes(text string) string {
	tokens := d.tokens(straightQuotes.Replace(text))
	if own, ok := d.lexicon.(builtin); ok {
		own.addAccents(tokens)
	}
	chooseLanguages(tokens)
	parts := make([]string, 0, len(tokens))
	for _, t := range tokens {
		if t.lang != noLanguage {
			parts = append(parts, strings.TrimSpace(d.readToken(t)))
		} else if mark := pauseOf(t.text); mark != "" {
			parts = append(parts, mark)
		}
	}
	out := attachMarks.Replace(strings.Join(parts, " "))
	for _, mark := range []string{".", ","} {
		for strings.Contains(out, mark+mark) {
			out = strings.ReplaceAll(out, mark+mark, mark)
		}
	}
	return out
}

var attachMarks = strings.NewReplacer(" .", ".", " ,", ",", " !", "!", " ?", "?", " ;", ";", " :", ":")

// pauseOf returns what the model gets for a mark, or "" for those without a sound. The
// normalizer has done that already, but not for what is in <en>.
func pauseOf(mark string) string {
	switch mark {
	case ",", ".", "!", "?":
		return mark
	case ";", ":":
		return ","
	case "…", "‥", "․":
		return "."
	}
	return ""
}

func (d *Dict) tokens(text string) []token {
	var tokens []token
	reToken().each(text, func(c *captures) bool {
		if span, ok := c.group(1); ok {
			inner := strings.TrimSpace(reStripTag().replaceAll(span, ""))
			reMarkedToken().each(inner, func(c *captures) bool {
				if word, ok := c.group(1); ok {
					tokens = append(tokens, d.markedWord(word))
				} else {
					tokens = append(tokens, token{text: c.text(2)})
				}
				return true
			})
		} else if word, ok := c.group(2); ok {
			tokens = append(tokens, d.word(word))
		} else {
			tokens = append(tokens, token{text: c.text(3)})
		}
		return true
	})
	return tokens
}

// word looks a word up. An unknown one is Vietnamese if it has an accent.
func (d *Dict) word(text string) token {
	t := token{text: text, lang: english, known: true}
	lower := toLower(text)
	if phonemes, ok := d.LookupMerged(lower); ok {
		if !strings.Contains(phonemes, "<en>") {
			t.lang = vietnamese
		}
		t.vi = plainReading(phonemes)
		t.en = t.vi
	} else if vi, en, ok := d.LookupCommon(lower); ok {
		t.lang, t.vi, t.en = shared, strings.TrimSpace(vi), plainReading(en)
	} else {
		t.known = false
		if strings.ContainsFunc(lower, func(r rune) bool { return viLetterSet().contains(r) }) {
			t.lang = vietnamese
		}
	}
	return t
}

// markedWord looks up a word that is to be read in English.
func (d *Dict) markedWord(text string) token {
	t := token{text: text, lang: english, marked: true}
	lower := toLower(text)
	if phonemes, ok := d.LookupMerged(lower); ok {
		t.known, t.en = true, plainReading(phonemes)
	} else if _, en, ok := d.LookupCommon(lower); ok && en != "" {
		t.known, t.en = true, plainReading(en)
	}
	return t
}

// chooseLanguages settles the language of the shared words, run by run. The nearest
// word of one language on either side decides. Marks do not count as distance, but
// the end of a sentence and brackets end the search.
func chooseLanguages(tokens []token) {
	type anchor struct {
		lang     language // noLanguage if there is none
		distance int
	}
	// What is right of each token, from the end on, as one look ahead per run would
	// take quadratic time.
	right := make([]anchor, len(tokens))
	for i := len(tokens) - 2; i >= 0; i-- {
		switch next := tokens[i+1]; {
		case endsPhrase(next.text):
		case next.lang == noLanguage:
			right[i] = right[i+1]
		case next.lang == shared:
			if right[i] = right[i+1]; right[i].lang != noLanguage {
				right[i].distance++
			}
		default:
			right[i] = anchor{next.lang, 1}
		}
	}

	// A text without a word that is only Vietnamese is English: "I can do it".
	fallback := english
	if slices.ContainsFunc(tokens, func(t token) bool { return t.lang == vietnamese }) {
		fallback = vietnamese
	}
	left := noLanguage // of the last word, as that has its language by then
	for i := 0; i < len(tokens); i++ {
		if tokens[i].lang != shared {
			if endsPhrase(tokens[i].text) {
				left = noLanguage
			} else if tokens[i].lang != noLanguage {
				left = tokens[i].lang
			}
			continue
		}
		start := i
		for i+1 < len(tokens) && tokens[i+1].lang == shared {
			i++
		}
		run, next := tokens[start:i+1], right[i]
		lang := left
		switch {
		case left == noLanguage && next.lang == noLanguage:
			lang = fallback
		case left == noLanguage:
			lang = next.lang
		case next.lang == noLanguage || next.distance > 1:
		case left != next.lang && !slices.ContainsFunc(run, isLongerThanLetter):
			// Single letters belong to what follows: "a còng", "core i chín".
			lang = next.lang
		case left != next.lang:
			// In between the two, words are more often part of the English phrase:
			// "let's go ăn".
			lang = english
		}
		for k := range run {
			run[k].lang = lang
		}
		left = lang
	}
}

func endsPhrase(mark string) bool { return strings.Contains(".!?;:()[]{}", mark) }

func isLongerThanLetter(t token) bool {
	_, n := nextRune(t.text, 0)
	return n < len(t.text)
}

// readToken returns the phonemes of a word.
func (d *Dict) readToken(t token) string {
	switch {
	case !t.known:
		return d.readUnknown(toLower(t.text), t.lang)
	case t.lang != english:
		return t.vi
	case !t.marked && (t.text == "a" || t.text == "A"):
		return "ɐ" // the article, not the name of the letter
	}
	return t.en
}

// lookup returns the phonemes of a word in lang.
func (d *Dict) lookup(word string, lang language) (phonemes string, ok bool) {
	if phonemes, ok := d.LookupMerged(word); ok {
		return plainReading(phonemes), true
	}
	vi, en, ok := d.LookupCommon(word)
	if lang == english && en != "" || vi == "" {
		return plainReading(en), ok
	}
	return strings.TrimSpace(vi), ok
}

// vowels are those of both languages.
const vowels = "aeiouyàáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ"

// spellingCost is what a part of an unknown word costs on top of its length if it is
// spelled. A word of the dictionary costs 1.
const spellingCost = 4

// A cut is a way to cut the start of an unknown word: the last part, and how good it is
// all in all.
type cut struct {
	from     int // where the last part starts; the best way to there comes before it
	cost     int
	strange  bool   // not every part is a common English word
	vowels   int    // parts that start with a vowel
	phonemes string // of the last part
}

func (c *cut) isBetter(other *cut) bool {
	switch {
	case c.cost != other.cost:
		return c.cost < other.cost
	case c.strange != other.strange:
		return other.strange
	}
	return c.vowels < other.vowels
}

// readUnknown reads a word in lower case that the dictionary does not have.
func (d *Dict) readUnknown(word string, lang language) string {
	if phonemes, ok := readBorrowed(word); ok {
		return phonemes
	}
	_, isOwn := d.lexicon.(builtin)
	if lang == english || isOwn && isForeign(word) && !isJoined(word) {
		if phonemes, ok := d.readName(word); ok {
			return phonemes
		}
	}
	return d.cutWord(word, lang)
}

// cutWord cuts a word in lower case that the dictionary does not have into words
// that it has, as few as it can: "xinchàobạn" is "xin chào bạn". Up to three letters in
// a row can be spelled, at a high price: "chunkr" is "chunk" and "r". Among equal
// ways it takes one with only common English words ("more home", not "mo rehome"), or
// else the one that starts the fewest parts with a vowel, as syllables like to start with
// a consonant ("du lux", not "dul ux"), and then the one with the longest last part ("vin
// homes", not "vinho mes"). It keeps only the best way to each letter, so that what comes
// after that can not change it any more.
func (d *Dict) cutWord(word string, lang language) string {
	ends := make([]int, 1, len(word)+1) // where each letter ends, after 0
	for i := range word {
		if i > 0 {
			ends = append(ends, i)
		}
	}
	ends = append(ends, len(word))
	best := make([]*cut, len(ends)) // to read the first letters
	best[0] = &cut{}
	for i, base := range best[:len(best)-1] {
		if base == nil {
			continue
		}
		hasVowel, hasConsonant := false, false
		for j := i + 1; j < len(ends); j++ {
			part, letters := word[ends[i]:ends[j]], j-i
			if letters > 3 && !d.startsWord(part) {
				break // nor is any longer part a word
			}
			first, _ := nextRune(part, 0)
			last, _ := lastRune(part, len(part))
			if strings.ContainsRune(vowels, last) {
				hasVowel = true
			} else if isAlphabetic(last) {
				hasConsonant = true
			}
			next := cut{from: i, cost: base.cost + 1, strange: base.strange || !englishWords().has(part), vowels: base.vowels}
			if strings.ContainsRune(vowels, first) {
				next.vowels++
			}
			ok := false
			if hasVowel && hasConsonant {
				if next.phonemes, ok = d.lookup(part, lang); ok && isSpelledOut(next.phonemes, letters) {
					next.cost = base.cost + spellingCost + letters
				}
			}
			if !ok {
				if letters > 3 {
					continue
				}
				if next.phonemes = d.spell(part, lang); strings.TrimSpace(next.phonemes) == "" {
					continue // an entry of the dictionary without phonemes
				}
				next.cost = base.cost + spellingCost + letters
			}
			// The later i is, the shorter is the last part.
			if best[j] == nil || next.isBetter(best[j]) {
				best[j] = &next
			}
		}
	}
	if best[len(best)-1] == nil {
		return d.spell(word, lang)
	}
	var parts []string
	for i := len(best) - 1; i > 0; i = best[i].from {
		parts = append(parts, best[i].phonemes)
	}
	slices.Reverse(parts)
	return strings.Join(parts, " ")
}

// isSpelledOut finds entries of the dictionary that are no real words: abbreviations
// ("mbo" is read "em bi ô") and two words glued together.
func isSpelledOut(phonemes string, letters int) bool {
	primary, secondary := strings.Count(phonemes, "ˈ"), strings.Count(phonemes, "ˌ")
	return primary >= 2 || letters <= 4 && primary+secondary >= 2
}

// spell reads each letter for itself, without spaces in between. A letter that the
// dictionary does not have stays as it is, among them "đ" in that of sea-g2p.
func (d *Dict) spell(word string, lang language) string {
	var b strings.Builder
	for _, r := range word {
		if phonemes, ok := d.lookup(string(r), lang); ok {
			b.WriteString(plainReading(phonemes))
		} else {
			b.WriteRune(r)
		}
	}
	return b.String()
}
