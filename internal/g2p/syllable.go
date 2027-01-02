package g2p

import (
	"slices"
	"strings"
)

// This file reads Vietnamese syllables by rule: a start, a rhyme and a tone make the sound.
// The alphabet is that of sea-g2p, as the model knows no other. Of its 17,005 words with
// Vietnamese accents the rules read all but a few hundred the same;
// testdata/vi_dict_differences.tsv lists those, and why.

// onsets are the consonants that a syllable can start with, and their sounds. The longer
// ones come first. "gi" and "qu" are not among them: see readSyllable.
var onsets = [][2]string{
	{"ngh", "ŋ"}, {"ch", "tʃ"}, {"gh", "ɣ"}, {"kh", "x"}, {"ng", "ŋ"}, {"nh", "ɲ"}, {"ph", "f"}, {"th", "t"}, {"tr", "tʃ"},
	{"b", "b"}, {"c", "k"}, {"d", "z"}, {"đ", "ɗ"}, {"g", "ɣ"}, {"h", "h"}, {"k", "k"}, {"l", "l"}, {"m", "m"}, {"n", "n"},
	{"p", "p"}, {"r", "ɹ"}, {"s", "s"}, {"t", "t̪"}, {"v", "v"}, {"x", "s"}, {"", ""},
}

// A rhyme is the sound of what follows the start. The stress comes after glide and the tone
// after vowel.
type rhyme struct {
	glide, vowel, end string
	isStop            bool // whether it ends in a stop, which goes with two tones only
}

// rhymes has all rhymes of the language, without tone signs.
var rhymes = onFirstUse(func() map[string]rhyme {
	ends := map[string]string{"-": "", "c": "c", "ch": "c", "k": "c", "m": "m", "n": "n", "ng": "ŋ", "nh": "ɲ", "p": "p", "t": "t̪", "i": "j", "y": "j", "o": "w", "u": "w"}
	all := map[string]rhyme{}
	for _, v := range []struct {
		letters, glide, vowel string
		ends                  string // as they are written, "-" for none
	}{
		{"a", "", "aː", "- c m n ng p t i o"},
		{"a", "", "a", "y u"},
		{"a", "", "e-", "ch nh"},
		{"ă", "", "a", "c k m n ng p t"},
		{"â", "", "ə", "c m n ng p t u"},
		{"ây", "", "əɪ", "-"},
		{"e", "", "ɛ", "- c m n ng p t o"},
		{"ê", "", "e", "- ch m n nh p t u"},
		{"i", "", "i", "- ch m n nh p t u"},
		{"ia", "", "iə", "-"},
		{"iê", "", "iɛ", "c m n ng p t u"},
		{"y", "", "i", "- ch n nh p t"},
		{"yê", "", "iɛ", "m n ng t u"},
		{"o", "", "ɔ", "- m n ng p t i"},
		{"oo", "", "ɔ", "ng"},
		{"ô", "", "o", "- m n ng p t i"},
		{"ơ", "", "əː", "- m n p t i"},
		{"u", "", "u", "- c m n ng p t i"},
		{"ua", "", "uə", "-"},
		{"uô", "", "uə", "c m n ng p t i"},
		{"ư", "", "y", "- c m n ng t i"},
		{"ưa", "", "yə", "-"},
		{"ươ", "", "yə", "c m n ng p t i u"},
		{"oa", "w", "aː", "- c m n ng p t i o"},
		{"oa", "w", "a", "y"},
		{"oa", "w", "e-", "ch nh"},
		{"oă", "w", "a", "c m n ng t"},
		{"oe", "w", "ɛ", "- m n t o"},
		{"uâ", "w", "ə", "n ng t"},
		{"uây", "w", "əɪ", "-"},
		{"uê", "w", "e", "- ch nh"},
		{"uơ", "w", "əː", "-"},
		{"uy", "w", "i", "- ch n nh p t u"},
		{"uya", "w", "iə", "-"},
		{"uyê", "w", "iɛ", "n t"},
	} {
		for _, end := range strings.Fields(v.ends) {
			all[v.letters+strings.TrimPrefix(end, "-")] = rhyme{v.glide, v.vowel, ends[end], strings.Contains("c ch k p t", end)}
		}
	}
	// A rounded "c" sounds like a "k".
	all["oc"] = rhyme{"", "ɔ", "k", true}
	all["ôc"] = rhyme{"", "o", "k", true}
	all["ooc"] = rhyme{"w", "ɔ", "k", true}
	all["ưu"] = rhyme{"", "i", "w", false}
	return all
})

// unstressed words carry little meaning, so that people say them lightly.
var unstressed = setOf(`bị bởi cho chưa chẳng con các cái còn của dù dẫu hoặc khi khoảng không là lúc mà mọi mỗi như nhưng
	những nên nếu phải sẽ thì tới từ và vì vẫn với đang đã được đến để`)

// toneLetters has the vowels without a tone sign, and then those with each of the signs, in
// the same order.
var toneLetters = [...]string{"aăâeêioôơuưy", "áắấéếíóốớúứý", "àằầèềìòồờùừỳ", "ảẳẩẻểỉỏổởủửỷ", "ãẵẫẽễĩõỗỡũữỹ", "ạặậẹệịọộợụựỵ"}

// tones are written as numbers, as eSpeak NG does, in the order of toneLetters.
var tones = [...]string{"", "ɜ", "2", "4", "5", "6"}

const rising, falling = 1, 5 // the tones of syllables that end in a stop

type toneLetter struct {
	plain string
	tone  int
}

var toneOf = onFirstUse(func() map[rune]toneLetter {
	letters := map[rune]toneLetter{}
	for tone, row := range toneLetters {
		for i, r := range []rune(row) {
			letters[r] = toneLetter{string([]rune(toneLetters[0])[i]), tone}
		}
	}
	return letters
})

// longestSyllable is the length in bytes of "nghiêng", which is the longest one, and some
// room for its accents.
const longestSyllable = 16

// splitTone takes the tone sign off a word. It can be on any vowel. There is no answer for
// a word with two signs.
func splitTone(word string) (plain string, tone int, ok bool) {
	if len(word) > longestSyllable {
		return "", 0, false
	}
	var b strings.Builder
	for _, r := range word {
		letter, isVowel := toneOf()[r]
		if !isVowel {
			b.WriteRune(r)
			continue
		}
		if letter.tone != 0 {
			if tone != 0 {
				return "", 0, false
			}
			tone = letter.tone
		}
		b.WriteString(letter.plain)
	}
	return b.String(), tone, true
}

// splitOnset returns the sound of how a syllable without tone sign starts, and its rhyme.
func splitOnset(plain string) (onset string, rest rhyme, ok bool) {
	if after, found := strings.CutPrefix(plain, "gi"); found {
		// "gì", "gìn" and "giếng" have one i for both, but not "giê".
		rest, ok = rhymes()[after]
		if both, found := rhymes()["i"+after]; found && (!ok || strings.HasPrefix(after, "ê")) {
			rest, ok = both, true
		}
		return "z", rest, ok && !strings.HasPrefix(after, "i")
	}
	if after, found := strings.CutPrefix(plain, "qu"); found {
		// The u sounds as in "uy" and "uốc" before these two, and else like a w.
		if strings.HasPrefix(after, "y") || strings.HasPrefix(after, "ô") {
			rest, ok = rhymes()["u"+after]
			return "k", rest, ok
		}
		rest, ok = rhymes()[after]
		return "kw", rest, ok && rest.glide == "" && !strings.ContainsAny(after[:1], "ou") && !strings.HasPrefix(after, "ư")
	}
	for _, o := range onsets {
		if after, found := strings.CutPrefix(plain, o[0]); found {
			rest, ok = rhymes()[after]
			return o[1], rest, ok
		}
	}
	return "", rhyme{}, false
}

// readSyllable reads a Vietnamese syllable in lower case. It takes each that can be spelled,
// whether there is such a word or not.
func readSyllable(word string) (phonemes string, ok bool) {
	plain, tone, ok := splitTone(word)
	if !ok {
		return "", false
	}
	onset, r, ok := splitOnset(plain)
	if !ok {
		return "", false
	}
	if r.isStop {
		if tone == 0 {
			tone = rising // "Đăk", "xôp", and all such words from other languages
		}
		if tone != rising && tone != falling {
			return "", false
		}
	}
	stress, sign := "ˈ", tones[tone]
	if unstressed.has(word) {
		stress = "ˌ"
	}
	if tone == 0 && (strings.HasSuffix(plain, "âu") || strings.HasSuffix(plain, "êu") && r.vowel == "e" || plain == "giêng") {
		sign = "1" // no tone has a sign only here
	}
	return onset + r.glide + stress + r.vowel + sign + r.end, true
}

// vietnameseLetters are in no other language that is often quoted.
const vietnameseLetters = "ăôêơưđắấếốớứằầềồờừảẳẩẻểỉỏổởủửỷẵẫẽễĩỗỡũữỹạặậẹệịọộợụựỵ"

// funOnsets has how people spell the start of a syllable for fun, as in "zậy" and "wá".
var funOnsets = map[byte]string{'f': "ph", 'j': "d", 'w': "qu", 'z': "d"}

// readFunSyllable reads a syllable that may have one of funOnsets.
func readFunSyllable(word string) (phonemes string, ok bool) {
	if word == "" {
		return "", false
	}
	if onset, found := funOnsets[word[0]]; found {
		word = onset + word[1:]
	}
	return readSyllable(word)
}

// readBorrowed reads a word of several syllables with accents, which most often is one from
// another language: "nitơ", "phaolô". It gives up on "josé" and the like, which are not in
// Vietnamese.
func readBorrowed(word string) (phonemes string, ok bool) {
	if !strings.ContainsAny(word, vietnameseLetters) || strings.Trim(word, vowels) == "" {
		return "", false
	}
	return readJoined(word)
}

// isForeign reports whether a word has accents, but none that only Vietnamese has. One "ô" or
// "ê" can be French: "Rhône", but not "phôtô".
func isForeign(word string) bool {
	if ascii := asciiLetters(word); isASCII(word) || ascii == "" || isPlainSyllable(ascii) {
		return false // nor is "càp", which has the wrong tone for a syllable
	}
	if isASCIILower(rune(word[0])) && (word[1] == 'r' || word[1] == 'l') {
		if _, ok := readSyllable(word[1:]); ok {
			return false // "Krông"
		}
	}
	circumflexes := 0
	for _, r := range word {
		if r == 'ô' || r == 'ê' || r == 'â' {
			circumflexes++
		} else if strings.ContainsRune(vietnameseLetters, r) {
			return false
		}
	}
	return circumflexes < 2
}

// isJoined reports whether a word is made of Vietnamese syllables: "xinchào".
func isJoined(word string) bool {
	_, ok := readJoined(word)
	return ok
}

// readJoined reads a word of two or more syllables.
func readJoined(word string) (phonemes string, ok bool) {
	// The best way to read the first letters is that with the fewest syllables, and then
	// with the fewest ones that start with a vowel: "ni tơ", not "nit ơ".
	type way struct {
		from              int // where the last syllable starts
		sounds            string
		syllables, vowels int
	}
	best := make([]way, len(word)+1)
	for end := 1; end < len(best); end++ {
		for start := max(0, end-longestSyllable); start < end; start++ {
			base, part := best[start], word[start:end]
			if start > 0 && base.syllables == 0 {
				continue
			}
			sounds, ok := readFunSyllable(part)
			if !ok {
				continue
			}
			next := way{start, sounds, base.syllables + 1, base.vowels}
			if first, _ := nextRune(part, 0); strings.ContainsRune(vowels, first) {
				next.vowels++
			}
			if b := best[end]; b.syllables == 0 || next.syllables < b.syllables || next.syllables == b.syllables && next.vowels < b.vowels {
				best[end] = next
			}
		}
	}
	if best[len(word)].syllables < 2 {
		return "", false
	}
	var parts []string
	for end := len(word); end > 0; end = best[end].from {
		parts = append(parts, best[end].sounds)
	}
	slices.Reverse(parts)
	return strings.Join(parts, " "), true
}
