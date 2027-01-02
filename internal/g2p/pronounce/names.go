package pronounce

import (
	"slices"
	"strings"
)

// The model has learned from the names in an American dictionary, and there are names
// that it can not know from there.

// latinEndings are those of the families of plants and animals. They are read alike in
// all languages that read Latin in the English way.
var latinEndings = []struct{ letters, sounds string }{
	{"aceae", Encode("ˈeɪsiiː")},
	{"idae", Encode("ᵻdˌiː")},
	{"inae", Encode("ˈaɪniː")},
	{"oidea", Encode("ˈɔɪdiə")},
	{"iformes", Encode("ɪfˈɔːɹmiːz")},
}

// ReadLatin reads the name of a family, such as "noctuidae", if word is one.
func ReadLatin(word string) (phonemes string, ok bool) {
	for _, ending := range latinEndings {
		stem, found := strings.CutSuffix(word, ending.letters)
		if !found || len(stem) < 2 || !strings.ContainsAny(stem, "aeiouy") {
			continue
		}
		s := []byte(fixStress(theModel().sounds(stem)))
		if strings.ContainsFunc(ending.sounds, func(r rune) bool { return isVowel(byte(r)) && stress(byte(r)) == 1 }) {
			for i, c := range s {
				if isVowel(c) && stress(c) == 1 {
					s[i] = withStress(c, 2)
				}
			}
		}
		var b strings.Builder
		write(&b, string(s)+ending.sounds)
		return b.String(), true
	}
	return "", false
}

// isChemical is for "pyridine" and the like, that end in a silent e.
func isChemical(word string) bool {
	return !strings.HasSuffix(word, "mine") && slices.ContainsFunc([]string{"ene", "ine", "one", "ide", "rate"}, func(ending string) bool { return strings.HasSuffix(word, ending) })
}

// Many names come from languages in which each syllable ends in a vowel or n, and each
// letter has one sound: "binomo", "sakurazora". A model of English makes "bye-nomo" of
// that.
var (
	openOnsets = map[string]string{
		"": "", "b": "b", "c": "k", "ch": "tʃ", "d": "d", "f": "f", "g": "ɡ", "h": "h", "j": "dʒ", "k": "k", "kh": "k",
		"l": "l", "m": "m", "n": "n", "p": "p", "ph": "f", "r": "ɹ", "s": "s", "sh": "ʃ", "t": "t", "ts": "ts", "v": "v",
		"w": "w", "y": "j", "z": "z",
		"bl": "bl", "br": "bɹ", "cl": "kl", "cr": "kɹ", "dr": "dɹ", "fl": "fl", "fr": "fɹ", "gl": "ɡl", "gr": "ɡɹ", "kl": "kl",
		"kr": "kɹ", "pl": "pl", "pr": "pɹ", "tl": "tl", "tr": "tɹ",
		"ng": "ŋ", // elsewhere it is an n and a g: "ngotacto", but "hanga"
	}
	openVowels = map[string]string{"a": "ɑː", "e": "ɛ", "i": "i", "o": "oʊ", "u": "uː", "ai": "aɪ", "ei": "eɪ"}

	// Only in Japanese names: "shougyou".
	japaneseOnsets = map[string]string{"by": "bj", "gy": "ɡj", "hy": "hj", "ky": "kj", "my": "mj", "ny": "nj", "py": "pj", "ry": "ɹj"}
	japaneseVowels = map[string]string{"aa": "ɑː", "ii": "iː", "ou": "oʊ", "uu": "uː"}
)

// looksJapanese is for a word that may be read by ReadOpen.
func looksJapanese(word string) bool {
	if strings.ContainsAny(strings.ReplaceAll(word, "ch", ""), "clvx") {
		return false
	}
	return strings.ContainsAny(word, "kwyz") || strings.Contains(word, "ji") || strings.Contains(word, "shi") || strings.Contains(word, "tsu")
}

// ReadOpen reads a name of at least two such syllables that ends in a vowel, if word is
// one. "marine" and the like are left to the model, except for names that look Japanese.
func ReadOpen(word string) (phonemes string, ok bool) {
	type syllable struct{ letters, onset, vowel, coda string }
	isJapanese := looksJapanese(word)
	// In other languages it is hard to tell whether two vowels are one syllable.
	isSurelyJapanese := isJapanese && slices.ContainsFunc([]string{"shi", "sho", "shu", "tsu", "ryo", "ryu", "kyo", "jou"}, func(s string) bool { return strings.Contains(word, s) })
	isVowelLetter := func(i int) bool { return i < len(word) && strings.IndexByte("aeiou", word[i]) >= 0 }
	var syllables []syllable
	for i := 0; i < len(word); {
		start := i
		for i < len(word) && !isVowelLetter(i) {
			i++
		}
		s := syllable{letters: word[start:i]}
		onset := s.letters
		if len(onset) == 2 && onset[0] == onset[1] && start > 0 {
			onset = onset[1:] // "cassara"
		}
		var known bool
		if s.onset, known = openOnsets[onset]; !known && isJapanese {
			s.onset, known = japaneseOnsets[onset]
		}
		if !known || i == len(word) || onset == "" && start > 0 && !isSurelyJapanese {
			return "", false
		}
		s.vowel = word[i : i+1]
		if i+1 < len(word) && (openVowels[word[i:i+2]] != "" || isJapanese && japaneseVowels[word[i:i+2]] != "") {
			s.vowel = word[i : i+2]
		}
		i += len(s.vowel)
		if strings.HasPrefix(word[i:], "n") && !isVowelLetter(i+1) && i+1 < len(word) && word[i+1] != 'n' && word[i+1] != 'y' {
			s.coda = "n"
			if word[i+1] == 'k' || word[i+1] == 'g' {
				s.coda = "ŋ"
			}
			i++
		}
		syllables = append(syllables, s)
	}
	last := len(syllables) - 1
	if last < 1 || syllables[last].vowel == "e" && (!isJapanese || isChemical(word)) {
		return "", false
	}
	var b strings.Builder
	for i, s := range syllables {
		if s.vowel == "e" || s.vowel == "i" {
			switch {
			case s.letters == "c":
				s.onset = "s"
			case s.letters == "cc":
				s.onset = "tʃ"
			case s.letters == "g" && !isJapanese:
				s.onset = "dʒ"
			}
		}
		vowel, ok := openVowels[s.vowel]
		switch {
		case !ok:
			vowel = japaneseVowels[s.vowel]
		case i == last && s.vowel == "a":
			vowel = "ə"
		case i == last && s.vowel == "e":
			vowel = "eɪ"
		case i == last:
		case s.coda != "" && s.vowel == "i":
			vowel = "ɪ"
		case strings.HasPrefix(syllables[i+1].letters, "r") && s.vowel == "o":
			vowel = "ɔː"
		case strings.HasPrefix(syllables[i+1].letters, "r") && s.vowel == "u":
			vowel = "ʊ"
		case i == last-1 && s.vowel == "i":
			vowel = "iː"
		}
		b.WriteString(s.onset)
		if i == last-1 {
			b.WriteString(primary)
		} else if i == 0 && last > 2 {
			b.WriteString(secondary)
		}
		b.WriteString(vowel + s.coda)
	}
	return b.String(), true
}

// Names from China have one of these at the start of each syllable and one at its end.
var (
	pinyinOnsets = map[string]string{
		"b": "b", "p": "p", "m": "m", "f": "f", "d": "d", "t": "t", "n": "n", "l": "l", "g": "ɡ", "k": "k", "h": "h", "j": "dʒ",
		"q": "tʃ", "x": "ʃ", "zh": "dʒ", "ch": "tʃ", "sh": "ʃ", "r": "ɹ", "z": "z", "c": "ts", "s": "s", "y": "j", "w": "w",
	}
	// "'" is where the stress may be.
	pinyinRhymes = map[string]string{
		"a": "'ɑː", "ai": "'aɪ", "ao": "'aʊ", "an": "'ɑːn", "ang": "'ɑːŋ", "e": "'ʌ", "ei": "'eɪ", "en": "'ʌn", "eng": "'ʌŋ",
		"i": "'iː", "ia": "j'ɑː", "ie": "j'ɛ", "iao": "j'aʊ", "iu": "j'oʊ", "ian": "j'ɛn", "in": "'ɪn", "iang": "j'ɑːŋ",
		"ing": "'ɪŋ", "iong": "j'ʊŋ", "o": "'oʊ", "ou": "'oʊ", "ong": "'ʊŋ", "u": "'uː", "ua": "w'ɑː", "uo": "w'oʊ",
		"uai": "w'aɪ", "ui": "w'eɪ", "uan": "w'ɑːn", "un": "w'ʌn", "uang": "w'ɑːŋ", "ue": "w'ɛ",
	}
)

// goTogether reports whether an onset and a rhyme make a syllable of Chinese.
func goTogether(onset, rhyme string) bool {
	switch onset {
	case "j", "q", "x":
		return rhyme[0] == 'i' || rhyme[0] == 'u' && rhyme != "ua" && rhyme != "uai" && rhyme != "uang"
	case "g", "k", "h":
		return rhyme[0] != 'i'
	case "zh", "ch", "sh":
		return rhyme[0] != 'i' || rhyme == "i"
	case "z", "c", "s", "r":
		return rhyme[0] != 'i' && rhyme != "ua" && rhyme != "uai" && rhyme != "uang" || rhyme == "i"
	}
	return rhyme != "ua" && rhyme != "uai" && rhyme != "uang"
}

// ReadPinyin reads a name of at least two such syllables, if word is one and has letters
// that are typical of them: "zhangjiajie".
func ReadPinyin(word string) (phonemes string, ok bool) {
	if !strings.Contains(word, "zh") && !strings.HasPrefix(word, "xi") && !strings.HasPrefix(word, "xu") && !strings.HasPrefix(word, "qi") &&
		!slices.ContainsFunc([]string{"iao", "iang", "uang", "iong"}, func(s string) bool { return strings.Contains(word, s) }) {
		return "", false
	}
	// The fewest syllables that make up the word up to each letter.
	best := make([][]string, len(word)+1)
	for from := range len(word) {
		if from > 0 && best[from] == nil {
			continue
		}
		for onset := 1; onset <= 2; onset++ {
			for to := from + onset + 1; to <= min(from+onset+4, len(word)); to++ {
				start, rhyme := pinyinOnsets[word[from:from+onset]], pinyinRhymes[word[from+onset:to]]
				if start != "" && rhyme != "" && goTogether(word[from:from+onset], word[from+onset:to]) && (best[to] == nil || len(best[to]) > len(best[from])+1) {
					best[to] = append(slices.Clone(best[from]), start+rhyme)
				}
			}
		}
	}
	syllables := best[len(word)]
	if len(syllables) < 2 {
		return "", false
	}
	for i, s := range syllables {
		mark := ""
		if i == len(syllables)-1 {
			mark = primary
		} else if i == 0 {
			mark = secondary
		}
		phonemes += strings.Replace(s, "'", mark, 1)
	}
	return phonemes, true
}
