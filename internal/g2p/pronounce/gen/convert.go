package main

import (
	"regexp"
	"slices"
	"strings"
)

// isWeak is for the words that are hardly ever stressed.
func isWeak(word string) bool { return slices.Contains([]string{"a", "and", "in", "the", "le"}, word) }

// A phone is one of CMUdict, with the letters it is spelled with.
type phone struct {
	name    string
	stress  byte // '0' none, '1' primary, '2' secondary; 0 for consonants
	letters string
	at      int // where the letters start in the word
	piece   int // which piece of the word it is from
}

var consonants = map[string]string{
	"B": "b", "CH": "tʃ", "D": "d", "DH": "ð", "F": "f", "G": "ɡ", "HH": "h", "JH": "dʒ", "K": "k", "L": "l",
	"M": "m", "N": "n", "NG": "ŋ", "P": "p", "R": "ɹ", "S": "s", "SH": "ʃ", "T": "t", "TH": "θ", "V": "v",
	"W": "w", "Y": "j", "Z": "z", "ZH": "ʒ",
}

var vowels = map[string]string{
	"AA": "ɑː", "AE": "æ", "AH": "ʌ", "AO": "ɔː", "AW": "aʊ", "AY": "aɪ", "EH": "ɛ", "ER": "ɜː", "EY": "eɪ",
	"IH": "ɪ", "IY": "iː", "OW": "oʊ", "OY": "ɔɪ", "UH": "ʊ", "UW": "uː",
}

func (p phone) isVowel() bool { return p.stress != 0 }

// convert writes the phones of a word in the alphabet of the model, one string for each
// piece. CMUdict tells phonemes apart, and eSpeak NG, whose alphabet it is, also how they
// sound among their neighbors: the t of "water" is a flap, and that of "button" a stop
// of the breath.
func convert(word string, pieces []piece) []string {
	var phones []phone
	at := 0
	for i, p := range pieces {
		for _, name := range strings.Fields(p.phones) {
			ph := phone{name: name, letters: p.letters, at: at, piece: i}
			if last := name[len(name)-1]; '0' <= last && last <= '2' {
				ph.name, ph.stress = name[:len(name)-1], last
			}
			phones = append(phones, ph)
		}
		at += len(p.letters)
	}
	placeStress(word, phones)
	out := make([]string, len(pieces))
	for i := range phones {
		out[phones[i].piece] += sound(word, phones, i)
	}
	return out
}

func placeStress(word string, phones []phone) {
	var at []int // the vowels
	for i, p := range phones {
		if p.isVowel() {
			at = append(at, i)
		}
	}
	if len(at) > 0 {
		// The end of "ability".
		if last := at[len(at)-1]; last == len(phones)-1 && phones[last].name == "IY" && phones[last].stress == '2' {
			phones[last].stress = '0'
		}
	}
	// One syllable is the loudest, the first one that CMUdict has as such.
	loudest := -1
	for k := range at {
		if p := &phones[at[k]]; p.stress == '1' {
			if loudest >= 0 {
				p.stress = '2'
			} else {
				loudest = k
			}
		}
	}
	// CMUdict has none in "instagram" and "rehab".
	for _, fits := range []func(p phone) bool{
		func(p phone) bool { return p.stress == '2' },
		func(p phone) bool { return !slices.Contains([]string{"AH", "IH", "IY", "ER"}, p.name) },
		func(phone) bool { return true },
	} {
		for k := range at {
			if p := &phones[at[k]]; loudest < 0 && !isWeak(word) && fits(*p) {
				p.stress = '1'
				loudest = k
			}
		}
	}
	// Right beside it there is no room for a weaker stress.
	for _, k := range []int{loudest - 1, loudest + 1} {
		if loudest >= 0 && 0 <= k && k < len(at) && phones[at[k]].stress == '2' {
			phones[at[k]].stress = '3' // full vowel without stress
		}
	}
}

func sound(word string, phones []phone, i int) string {
	p := phones[i]
	var before, after, after2 phone
	if i > 0 {
		before = phones[i-1]
	}
	if i+1 < len(phones) {
		after = phones[i+1]
	}
	if i+2 < len(phones) {
		after2 = phones[i+2]
	}
	rest := word[p.at+len(p.letters):]
	if !p.isVowel() {
		switch p.name {
		case "T":
			if after.stress == '0' && !isHalfStressed(word, phones, i+1) && (before.isVowel() || before.name == "R") {
				if after2.name == "N" && isSilentBeforeN(after) && !(i+3 < len(phones) && phones[i+3].name == "T") {
					return "ʔ"
				}
				return "ɾ"
			}
		case "N":
			if after.name == "K" || after.name == "G" {
				return "ŋ"
			}
			if before.name == "AH" && before.stress == '0' && after.name != "T" && i >= 3 && phones[i-2].name == "T" && isSilentBeforeN(before) &&
				(phones[i-3].isVowel() || phones[i-3].name == "R") {
				return "n̩"
			}
		case "W":
			if before.name == "AH" && before.piece == p.piece {
				return ""
			}
		case "Y":
			if strings.Contains(p.letters, "i") && i > 0 && after.name != "UW" { // "million", but not "view"
				return "i"
			}
		case "R":
			switch {
			case before.name == "AY" && !after.isVowel():
				return "ɚ"
			case (before.name == "UH" || before.name == "AA") && after.isVowel():
				return "ɹɹ"
			}
		}
		return consonants[p.name]
	}

	mark := map[byte]string{'1': "ˈ", '2': "ˌ"}[p.stress]
	first := !slices.ContainsFunc(phones[:i], phone.isVowel)
	if p.stress == '0' {
		switch p.name {
		case "ER":
			if after.isVowel() {
				return "ɚɹ"
			}
			return "ɚ"
		case "AH", "IH", "IY":
			return weakVowel(word, phones, i, first)
		}
	}
	switch p.name {
	case "ER":
		if after.isVowel() {
			return mark + "ɜːɹ"
		}
	case "AE":
		if i == 0 && p.stress == '0' {
			return "ɐ"
		}
	case "AO", "AA":
		if p.letters == "o" && (after.name == "NG" || after.name == "F" || after.name == "S" && (strings.HasPrefix(rest, "ss") || strings.HasPrefix(rest, "st")) || rest == "th") ||
			p.name == "AO" && after.name == "L" && after2.name == "T" {
			return mark + "ɔ"
		}
	case "EH":
		if after.name == "R" && p.letters == "a" && (strings.HasPrefix(rest, "rr") || strings.HasPrefix(rest, "ra") || strings.HasPrefix(rest, "rity")) {
			return mark + "æ"
		}
	case "IH":
		if after.name == "R" && after2.isVowel() && p.letters == "e" && rest[0] == 'r' {
			return mark + "iə"
		}
	case "OW":
		if first && p.stress == '0' && strings.HasPrefix(word, "pro") {
			return "ə"
		}
	case "AH":
		if p.stress == '2' && i == 0 {
			mark = "" // un-
		}
	}
	return mark + vowels[p.name]
}

// What follows the i of "pollinate" and "primitive".
var reVerb = regexp.MustCompile(`^(?:[nt]at|tiv)`)

// isSilentBeforeN is for the vowel of "button" and "certain".
func isSilentBeforeN(p phone) bool {
	return p.name == "AH" && (p.letters == "e" || p.letters == "o" || p.letters == "ai")
}

// isHalfStressed is for the last syllable of "negative" and "novelist".
func isHalfStressed(word string, phones []phone, i int) bool {
	p := phones[i]
	if p.stress != '0' || p.name != "IH" && p.name != "AH" || p.letters[0] != 'i' && p.letters[0] != 'y' {
		return false
	}
	if slices.ContainsFunc(phones[i+1:], phone.isVowel) || i+1 == len(phones) || slices.Contains([]string{"NG", "K", "SH", "L"}, phones[i+1].name) {
		return false
	}
	for k := i - 1; k >= 0; k-- {
		if phones[k].isVowel() {
			return phones[k].stress == '0'
		}
	}
	return false
}

func weakVowel(word string, phones []phone, i int, first bool) string {
	p := phones[i]
	rest := word[p.at+len(p.letters):]
	var before, after phone
	if i > 0 {
		before = phones[i-1]
	}
	if i+1 < len(phones) {
		after = phones[i+1]
	}
	switch p.name {
	case "IY":
		switch {
		case after.isVowel() && first:
			return "iː"
		case after.isVowel() && after.stress != '0':
			return "ɪ"
		case first && strings.HasPrefix(word, "pre"):
			return "ɪ"
		case first && p.letters == "e" && len(phones) > i+1:
			return "ᵻ"
		}
		return "i"
	case "IH", "AH":
		if p.name == "AH" && after.name == "N" && before.name == "T" && isSilentBeforeN(p) && !(i+2 < len(phones) && phones[i+2].name == "T") && i >= 2 && (phones[i-2].isVowel() || phones[i-2].name == "R") {
			return ""
		}
		if isHalfStressed(word, phones, i) {
			return "ˌɪ"
		}
		switch p.letters[0] {
		case 'a':
			if p.name == "AH" && (i == 0 || isBeforeStress(phones, i)) {
				return "ɐ"
			}
			if strings.HasPrefix(rest, "ge") {
				return "ɪ"
			}
		case 'e':
			if strings.HasPrefix(rest, "st") || rest == "t" || rest == "ts" || strings.HasPrefix(rest, "ting") || strings.HasPrefix(rest, "ted") || !first && strings.HasPrefix(rest, "x") {
				return "ɪ" // "market", "marketing", "alexander"
			}
			if first && strings.HasPrefix(word, "pre") {
				return "ɪ"
			}
			if rest == "d" || rest == "s" || first && p.letters == "e" && i > 0 && !strings.HasPrefix(rest, "r") {
				return "ᵻ"
			}
			if p.name == "IH" && i == 0 && (strings.HasPrefix(rest, "x") || len(rest) > 1 && (rest[0] == 'n' || rest[0] == 'm') && !strings.ContainsRune("aeiou", rune(rest[1]))) {
				return "ɛ"
			}
			if strings.HasPrefix(rest, "ss") {
				return "ə"
			}
		case 'i', 'y':
			if rest == "ty" || rest == "ties" || strings.HasPrefix(rest, "ble") || strings.HasPrefix(rest, "fy") || strings.HasPrefix(rest, "fie") || reVerb.MatchString(rest) {
				return "ᵻ"
			}
			return "ɪ"
		case 'u':
			switch {
			case p.name != "AH":
			case i == 0 || rest == "p":
				return "ʌ"
			case after.name == "W" && after.piece == p.piece:
				return "uː"
			case before.name == "Y" && after.name == "L":
				return "ʊ"
			case before.name == "Y":
				return "uː"
			}
		case 'o':
			if rest == "me" {
				return "ʌ"
			}
		}
		if p.name == "IH" {
			return "ɪ"
		}
	}
	return "ə"
}

// isBeforeStress reports whether the syllable after that of the vowel i is the loudest.
func isBeforeStress(phones []phone, i int) bool {
	k := slices.IndexFunc(phones[i+1:], phone.isVowel)
	return k >= 0 && phones[i+1+k].stress == '1'
}
