// Package g2p turns Vietnamese text, with English in it, into the phonemes that
// VieNeu-TTS v3-Turbo reads. It is a port of sea-g2p v0.13.1
// (https://github.com/pnnbao97/sea-g2p, Apache-2.0).
package g2p

import (
	"slices"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"
)

// The character tests and case mappings of Rust, which Go's package unicode
// answers differently. Where the two agree, use Go's own: unicode.IsSpace,
// strings.Fields and strings.TrimSpace are is_whitespace, split_whitespace and
// trim; unicode.IsControl is is_control.
//
// The crate regex has Unicode 16 and Go 1.27 has Unicode 17, so some 4,700
// characters that are new in it, most of them Chinese, count as letters only here.

// isWordRune reports whether the \w of a pattern matches r: letters, marks,
// decimal digits, connectors such as '_' and the two joiners, but not '²' or '½'.
func isWordRune(r rune) bool { return wordSet().contains(r) }

// isAlphabetic is Rust's char::is_alphabetic. Unlike unicode.IsLetter it takes
// letter numbers (Ⅳ) and the vowel signs of many scripts.
func isAlphabetic(r rune) bool { return alphabeticSet().contains(r) }

// isNumeric is Rust's char::is_numeric: unicode.IsNumber.
func isNumeric(r rune) bool { return unicode.IsNumber(r) }

// isAlphanumeric is Rust's char::is_alphanumeric. It is not \w: it takes '²' and
// leaves out '_' and most combining marks.
func isAlphanumeric(r rune) bool { return isAlphabetic(r) || isNumeric(r) }

// isUpper is Rust's char::is_uppercase, which also takes Ⅳ and Ⓐ.
func isUpper(r rune) bool {
	return unicode.IsUpper(r) || r > 0x7f && unicode.Is(unicode.Other_Uppercase, r)
}

// isLower is Rust's char::is_lowercase, which also takes ª and ⅳ.
func isLower(r rune) bool {
	return unicode.IsLower(r) || r > 0x7f && unicode.Is(unicode.Other_Lowercase, r)
}

// toLower is Rust's str::to_lowercase: strings.ToLower except for İ, which
// becomes two characters, and for Σ, which is ς at the end of a word.
func toLower(s string) string {
	if !strings.ContainsAny(s, "İΣ") {
		return strings.ToLower(s)
	}
	var b strings.Builder
	for i, r := range s {
		switch {
		case r == 'İ':
			b.WriteString("i̇")
		case r == 'Σ' && endsWord(s[:i], s[i+len("Σ"):]):
			b.WriteRune('ς')
		default:
			b.WriteRune(unicode.ToLower(r))
		}
	}
	return b.String()
}

// endsWord is the Final_Sigma condition of the Unicode standard for a letter
// between before and after: a cased letter comes before it and none after it,
// not counting marks and the like.
func endsWord(before, after string) bool {
	for before != "" {
		r, n := utf8.DecodeLastRuneInString(before)
		if !isCaseIgnorable(r) {
			if !isCased(r) {
				return false
			}
			break
		}
		before = before[:len(before)-n]
	}
	if before == "" {
		return false
	}
	for _, r := range after {
		if !isCaseIgnorable(r) {
			return !isCased(r)
		}
	}
	return true
}

func isCased(r rune) bool { return isUpper(r) || isLower(r) || unicode.IsTitle(r) }

func isCaseIgnorable(r rune) bool {
	return unicode.In(r, unicode.Mn, unicode.Me, unicode.Cf, unicode.Lm, unicode.Sk) ||
		strings.ContainsRune("'.:·\u0387\u055f\u05f4\u2018\u2019\u2024\u2027\ufe13\ufe52\ufe55\uff07\uff0e\uff1a", r)
}

// toUpper is Rust's str::to_uppercase: strings.ToUpper except for the letters
// whose capitals are several characters, such as ß.
func toUpper(s string) string {
	if strings.IndexFunc(s, func(r rune) bool { return longUpper[r] != "" }) < 0 {
		return strings.ToUpper(s)
	}
	var b strings.Builder
	for _, r := range s {
		if u := longUpper[r]; u != "" {
			b.WriteString(u)
		} else {
			b.WriteRune(unicode.ToUpper(r))
		}
	}
	return b.String()
}

// A runeSet is a set of characters: its ranges in order, and a bit for each
// character below setBits, where Vietnamese and its punctuation are.
type runeSet struct {
	ranges []runeRange
	bits   [setBits / 64]uint64
}

type runeRange struct{ lo, hi rune }

const setBits = 0x2400

func newRuneSet(ranges []runeRange) *runeSet {
	slices.SortFunc(ranges, func(a, b runeRange) int { return int(a.lo - b.lo) })
	s := &runeSet{}
	for _, r := range ranges {
		if n := len(s.ranges); n > 0 && r.lo <= s.ranges[n-1].hi+1 {
			s.ranges[n-1].hi = max(s.ranges[n-1].hi, r.hi)
		} else {
			s.ranges = append(s.ranges, r)
		}
	}
	for _, r := range s.ranges {
		for c := r.lo; c <= r.hi && c < setBits; c++ {
			s.bits[c/64] |= 1 << (c % 64)
		}
	}
	return s
}

func (s *runeSet) contains(r rune) bool {
	if uint32(r) < setBits {
		return s.bits[uint32(r)/64]>>(uint32(r)%64)&1 != 0
	}
	_, ok := slices.BinarySearchFunc(s.ranges, r, func(a runeRange, r rune) int {
		if a.hi < r {
			return -1
		}
		if a.lo > r {
			return 1
		}
		return 0
	})
	return ok
}

// negated returns every character that is not in s.
func (s *runeSet) negated() *runeSet {
	var out []runeRange
	next := rune(0)
	for _, r := range s.ranges {
		if r.lo > next {
			out = append(out, runeRange{next, r.lo - 1})
		}
		next = r.hi + 1
	}
	if next <= unicode.MaxRune {
		out = append(out, runeRange{next, unicode.MaxRune})
	}
	return newRuneSet(out)
}

// folded adds the characters that differ from one in s only by case, by simple
// case folding: 's' brings 'S' and 'ſ', 'k' brings 'K' and the Kelvin sign.
func (s *runeSet) folded() *runeSet {
	out := slices.Clone(s.ranges)
	size := 0
	for _, r := range s.ranges {
		size += int(r.hi-r.lo) + 1
	}
	if size > 500 {
		for _, r := range cased() {
			if s.contains(r) {
				out = appendFolds(out, r)
			}
		}
		return newRuneSet(out)
	}
	for _, r := range s.ranges {
		for c := r.lo; c <= r.hi; c++ {
			out = appendFolds(out, c)
		}
	}
	return newRuneSet(out)
}

func appendFolds(out []runeRange, r rune) []runeRange {
	for f := unicode.SimpleFold(r); f != r; f = unicode.SimpleFold(f) {
		out = append(out, runeRange{f, f})
	}
	return out
}

// cased returns the characters that have another case.
var cased = sync.OnceValue(func() []rune {
	var out []rune
	for _, c := range unicode.CaseRanges {
		for r := rune(c.Lo); r <= rune(c.Hi); r++ {
			// CaseRanges has ẞ but not ß, which has no single capital.
			for f := unicode.SimpleFold(r); f != r; f = unicode.SimpleFold(f) {
				out = append(out, f)
			}
		}
	}
	slices.Sort(out)
	return slices.Compact(out)
})

func setOfTables(tables ...*unicode.RangeTable) *runeSet {
	var out []runeRange
	add := func(lo, hi, stride rune) {
		if stride == 1 {
			out = append(out, runeRange{lo, hi})
			return
		}
		for r := lo; r <= hi; r += stride {
			out = append(out, runeRange{r, r})
		}
	}
	for _, t := range tables {
		for _, r := range t.R16 {
			add(rune(r.Lo), rune(r.Hi), rune(r.Stride))
		}
		for _, r := range t.R32 {
			add(rune(r.Lo), rune(r.Hi), rune(r.Stride))
		}
	}
	return newRuneSet(out)
}

var (
	wordSet = sync.OnceValue(func() *runeSet {
		return setOfTables(unicode.L, unicode.M, unicode.Nd, unicode.Nl, unicode.Pc, unicode.Other_Alphabetic, unicode.Join_Control)
	})
	alphabeticSet = sync.OnceValue(func() *runeSet {
		return setOfTables(unicode.L, unicode.Nl, unicode.Other_Alphabetic)
	})
	digitSet = sync.OnceValue(func() *runeSet { return setOfTables(unicode.Nd) })
	spaceSet = sync.OnceValue(func() *runeSet { return setOfTables(unicode.White_Space) })
)

func isASCIILetter(r rune) bool { return 'a' <= r && r <= 'z' || 'A' <= r && r <= 'Z' }

func isASCIILower(r rune) bool { return 'a' <= r && r <= 'z' }

func isASCIIAlphanumeric(r rune) bool { return isASCIILetter(r) || isDigit(r) }

func isASCII(s string) bool { return strings.IndexFunc(s, isNotASCII) < 0 }

func isNotASCII(r rune) bool { return r >= utf8.RuneSelf }

// all reports whether f holds for every character of s.
func all(s string, f func(rune) bool) bool {
	for _, r := range s {
		if !f(r) {
			return false
		}
	}
	return true
}
