package g2p

import (
	"strings"
	"sync"
	"unicode"
)

// This file follows src/lang/vi/translit.rs: foreign Latin letters become ASCII
// ("Müller" is "Muller"). Otherwise the last stage would put a space for them and
// so cut the word in two.

// plainLetters are letters that have no decomposition, because their mark is part
// of them.
var plainLetters = map[rune]string{
	'ß': "ss", 'ẞ': "SS", 'ø': "o", 'Ø': "O", 'ǿ': "o", 'Ǿ': "O", 'æ': "ae", 'Æ': "AE", 'œ': "oe", 'Œ': "OE",
	'ł': "l", 'Ł': "L", 'þ': "th", 'Þ': "TH", 'ð': "d", 'Ð': "D", 'ħ': "h", 'Ħ': "H", 'ŧ': "t", 'Ŧ': "T",
	'ı': "i", 'ĸ': "k", 'ŋ': "ng", 'Ŋ': "NG", 'ĳ': "ij", 'Ĳ': "IJ", 'ŀ': "l", 'Ŀ': "L", 'ŉ': "n", 'ſ': "s",
}

var viLetterSet = sync.OnceValue(func() *runeSet { return runesOf(viLetters) })

// runesOf is the set of the characters of s.
func runesOf(s string) *runeSet {
	var ranges []runeRange
	for _, r := range s {
		ranges = append(ranges, runeRange{r, r})
	}
	return newRuneSet(ranges)
}

// foldLetters writes the foreign Latin letters of text, which must be in NFC, in
// ASCII. Vietnamese letters and other scripts stay.
func foldLetters(text string) string {
	if isASCII(text) {
		return text
	}
	var b strings.Builder
	b.Grow(len(text))
	for _, r := range text {
		b.WriteString(foldLetter(r))
	}
	return b.String()
}

func foldLetter(r rune) string {
	if r < 0x80 || viLetterSet().contains(r) || !isAlphabetic(r) {
		return string(r)
	}
	if plain, ok := plainLetters[r]; ok {
		return plain
	}
	var plain []rune
	for _, d := range decompose(nil, r) {
		switch {
		case isASCIILetter(d):
			plain = append(plain, d)
		case !isCombining(d):
			return string(r)
		}
	}
	if plain == nil {
		return string(r)
	}
	return string(plain)
}

// isCombining goes by blocks, as upstream does.
func isCombining(r rune) bool { return unicode.Is(combiningBlocks, r) }

var combiningBlocks = &unicode.RangeTable{R16: []unicode.Range16{
	{Lo: 0x0300, Hi: 0x036f, Stride: 1},
	{Lo: 0x1ab0, Hi: 0x1aff, Stride: 1},
	{Lo: 0x1dc0, Hi: 0x1dff, Stride: 1},
	{Lo: 0x20d0, Hi: 0x20ff, Stride: 1},
	{Lo: 0xfe20, Hi: 0xfe2f, Stride: 1},
}}
