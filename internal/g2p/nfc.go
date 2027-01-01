package g2p

import (
	"cmp"
	"slices"
	"strings"
	"sync"
)

// nfc returns s, which must be UTF-8, in Unicode normalization form C. Text that is
// in it already, such as Vietnamese as most keyboards write it, comes back as it is.
func nfc(s string) string {
	t := nfcData()
	start := 0 // the last character that nothing before it can change
	for i, r := range s {
		if r < 0x300 || !t.active.contains(r) {
			start = i
			continue
		}
		return s[:start] + compose(s[start:])
	}
	return s
}

// decompose appends the canonical decomposition (NFD) of r to dst. Whether a part
// of it is an accent is for unicode.IsMark.
func decompose(dst []rune, r rune) []rune {
	if r < 0xc0 {
		return append(dst, r)
	}
	if s := r - hangulBase; s >= 0 && s < hangulCount {
		dst = append(dst, hangulL+s/hangulPerL, hangulV+s%hangulPerL/hangulPerV)
		if t := s % hangulPerV; t != 0 {
			dst = append(dst, hangulT+t)
		}
		return dst
	}
	parts, ok := nfcData().parts[r]
	if !ok {
		return append(dst, r)
	}
	dst = decompose(dst, parts[0])
	if parts[1] != 0 {
		dst = append(dst, parts[1])
	}
	return dst
}

// Korean syllables are composed by arithmetic.
const (
	hangulBase  = 0xac00
	hangulL     = 0x1100
	hangulV     = 0x1161
	hangulT     = 0x11a7 // one before the first, because 0 means none
	hangulPerV  = 28
	hangulPerL  = 21 * hangulPerV
	hangulCount = 19 * hangulPerL
)

type nfcTables struct {
	parts   map[rune][2]rune // what a character is made of; 0 if it is one
	pairs   map[[2]rune]rune
	classes map[rune]uint8 // the combining classes that are not 0
	active  *runeSet       // the characters that can change in NFC, or change what is before
}

var nfcData = sync.OnceValue(func() *nfcTables {
	t := &nfcTables{map[rune][2]rune{}, map[[2]rune]rune{}, map[rune]uint8{}, nil}
	active := []runeRange{{hangulV, hangulV + 20}, {hangulT + 1, hangulT + 27}}
	pairs := []rune(nfcPairs)
	for i := 0; i < len(pairs); i += 3 {
		pair := [2]rune(pairs[i+1 : i+3])
		t.parts[pairs[i]], t.pairs[pair] = pair, pairs[i]
		active = append(active, runeRange{pair[1], pair[1]})
	}
	oneWay := []rune(nfcOneWay)
	for i := 0; i < len(oneWay); i += 3 {
		t.parts[oneWay[i]] = [2]rune(oneWay[i+1 : i+3])
		active = append(active, runeRange{oneWay[i], oneWay[i]})
	}
	for _, c := range nfcClasses {
		for r := c.lo; r <= c.hi; r++ {
			t.classes[r] = c.class
		}
		active = append(active, runeRange{c.lo, c.hi})
	}
	t.active = newRuneSet(active)
	return t
})

// compose is NFC without the shortcut: decompose, sort the marks of each
// character by class, and put together what can be.
func compose(s string) string {
	t := nfcData()
	type char struct {
		r     rune
		class uint8
	}
	var chars []char
	var buf []rune
	for _, r := range s {
		buf = decompose(buf[:0], r)
		for _, d := range buf {
			chars = append(chars, char{d, t.classes[d]})
		}
	}
	for i := 0; i < len(chars); {
		n := i
		for n < len(chars) && chars[n].class != 0 {
			n++
		}
		slices.SortStableFunc(chars[i:n], func(a, b char) int { return cmp.Compare(a.class, b.class) })
		i = n + 1
	}

	out := chars[:0]
	starter := -1 // where in out the last character of class 0 is
	for _, c := range chars {
		// A mark of the same class in between, or any other character, blocks.
		if starter >= 0 && (starter == len(out)-1 || out[len(out)-1].class < c.class) {
			if r, ok := t.join(out[starter].r, c.r); ok {
				out[starter].r = r
				continue
			}
		}
		if c.class == 0 {
			starter = len(out)
		}
		out = append(out, c)
	}
	var b strings.Builder
	b.Grow(len(s))
	for _, c := range out {
		b.WriteRune(c.r)
	}
	return b.String()
}

// join returns the character that a and b compose to.
func (t *nfcTables) join(a, b rune) (rune, bool) {
	if l, v := a-hangulL, b-hangulV; l >= 0 && l < 19 && v >= 0 && v < 21 {
		return hangulBase + l*hangulPerL + v*hangulPerV, true
	}
	if s, x := a-hangulBase, b-hangulT; s >= 0 && s < hangulCount && s%hangulPerV == 0 && x > 0 && x < hangulPerV {
		return a + x, true
	}
	r, ok := t.pairs[[2]rune{a, b}]
	return r, ok
}
