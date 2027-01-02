package pronounce

import "strings"

// Forms of words that the dictionary does not have, but for the word itself: it has
// "bandage", but not "bandaging". The guess from the letters is worse for them, and a cut
// into words makes "abs tr acting" of "abstracting".

// An ending is what makes a form of a word.
type ending struct {
	letters string
	sounds  string                     // "" if that depends on the word
	change  func(stem string) []string // the words that stem may be of, the likeliest first
}

var endings = []ending{
	{"ies", "", func(stem string) []string { return []string{stem + "y"} }},
	{"es", "", func(stem string) []string { return []string{stem + "e", stem} }},
	{"s", "", func(stem string) []string { return []string{stem} }},
	{"ied", "", func(stem string) []string { return []string{stem + "y"} }},
	{"ed", "", beforeVowel},
	{"ing", "ɪŋ", beforeVowel},
	{"ers", "ɚz", beforeVowel},
	{"er", "ɚ", beforeVowel},
	{"ically", "li", func(stem string) []string { return []string{stem + "ic", stem + "ical"} }},
	{"ly", "li", func(stem string) []string { return []string{stem} }},
	{"iness", "nəs", func(stem string) []string { return []string{stem + "y"} }},
	{"ness", "nəs", func(stem string) []string { return []string{stem} }},
	{"less", "ləs", func(stem string) []string { return []string{stem} }},
}

// beforeVowel has the words that "ing" and the like come after: "make", "run", "walk".
func beforeVowel(stem string) []string {
	n := len(stem)
	isVowel := func(i int) bool { return strings.IndexByte("aeiou", stem[i]) >= 0 }
	isLong := false // of two syllables or more
	for i := 1; i < n-2; i++ {
		isLong = isLong || isVowel(i-1) && !isVowel(i)
	}
	switch {
	case stem[n-1] != stem[n-2]:
	case isLong && stem[n-1] == 'l':
		return []string{stem[:n-1], stem} // "modelling", and there is a name "Modell"
	default:
		return []string{stem, stem + "e", stem[:n-1]} // "billing", "finessing", "sledding"
	}
	if strings.IndexByte("cgsuvz", stem[n-1]) >= 0 || !isLong && !isVowel(n-1) && isVowel(n-2) && !isVowel(n-3) {
		return []string{stem + "e", stem} // "changing", "baking", but "visiting"
	}
	return []string{stem, stem + "e"}
}

// britishEndings has how words end in Britain, and in the dictionary.
var britishEndings = []struct{ british, american string }{
	{"isation", "ization"}, {"ising", "izing"}, {"ise", "ize"}, {"ysing", "yzing"}, {"yse", "yze"}, {"our", "or"}, {"oural", "oral"},
}

// shortestBase keeps "qing" and "vis" from being forms of words.
const shortestBase = 4

// lookupForm returns the sounds of a form of a word that lookupBase knows.
func lookupForm(word string, lookupBase func(base string) (sounds string, ok bool)) (sounds string, ok bool) {
	for _, e := range endings {
		stem, found := strings.CutSuffix(word, e.letters)
		if !found || len(stem) < shortestBase-1 {
			continue
		}
		for _, base := range e.change(stem) {
			if len(base) < shortestBase {
				continue
			}
			if sounds, ok := lookupBase(base); ok {
				if start, found := strings.CutSuffix(sounds, Encode("ət")); found && strings.HasSuffix(base, "ate") && e.sounds != "li" {
					sounds = start + Encode("ˌeɪt") // the dictionary has the noun "aggregate"
				}
				if sounds, ok := e.join(base, sounds); ok {
					return sounds, true
				}
			}
		}
	}
	return "", false
}

// lookupSpellings returns the sounds of a word of the dictionary, which may be spelled as in
// Britain.
func lookupSpellings(word string) (sounds string, ok bool) {
	if sounds, ok = lookup(word); ok || len(word) < shortestBase {
		return sounds, ok
	}
	for _, s := range britishEndings {
		if stem, found := strings.CutSuffix(word, s.british); found {
			return lookup(stem + s.american)
		}
	}
	return "", false
}

// join puts the sounds of an ending after those of word, which is spelled like base. It
// gives up if the ending is not that of such a word.
func (e *ending) join(base, word string) (sounds string, ok bool) {
	last := word[len(word)-1]
	is := func(sounds string) bool { return strings.IndexByte(Encode(sounds), last) >= 0 }
	isVoiceless := is("pkfθtsʃtʃ")
	trim := func(end string) bool {
		start, found := strings.CutSuffix(word, Encode(end))
		if found {
			word = start
		}
		return found
	}
	switch e.letters {
	case "s", "es", "ies":
		switch {
		case is("szʃʒtʃdʒ"):
			return word + Encode("ᵻz"), base[len(base)-1] == 'e' || e.letters != "s" // "boxes", but not "boxs"
		case e.letters == "es" && strings.IndexByte("eo", base[len(base)-1]) < 0: // "mentes"
			return "", false
		case isVoiceless:
			return word + Encode("s"), true
		}
		return word + Encode("z"), true
	case "ed", "ied":
		switch {
		case is("td"):
			return flap(word) + Encode("ᵻd"), true
		case isVoiceless:
			return word + Encode("t"), true
		}
		return word + Encode("d"), true
	case "ically":
		trim("əl")
	case "ly":
		if is("l") {
			return word + Encode("i"), true // "boastfully"
		}
	case "ing", "er", "ers":
		if is("ɚ") {
			word += Encode("ɹ") // "entering"
		}
		for _, c := range []string{"b", "d", "f", "ɡ", "k", "p", "z"} { // "cuddling"
			if trim(c + "əl") {
				word += Encode(c + "l")
			}
		}
		return flap(word) + Encode(e.sounds), true
	}
	return word + Encode(e.sounds), true
}

// flap is for the t of "hating", which is not that of "hate".
func flap(word string) string {
	n := len(word) - 1
	if n > 0 && word[n] == Encode("t")[0] && (isVowel(word[n-1]) || word[n-1] == Encode("ɹ")[0]) {
		return word[:n] + Encode("ɾ")
	}
	return word
}
