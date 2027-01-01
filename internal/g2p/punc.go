package g2p

import (
	"strings"
	"unicode"
)

// This file follows src/punc.rs: marks that stand side by side, and how a text
// ends. A clean end keeps the model from cutting off the last word.

// Only spaces and tabs join a run: two marks with a line break in between belong
// to two lines.
var rePunctRun = lazy(`[.,!?;:](?:[ \t]*[.,!?;:])+`)

// collapsePunctRuns leaves the strongest mark of every run, and the first one of
// those: "đi đâu? ." is "đi đâu?". A question without its mark would sound like a
// statement.
func collapsePunctRuns(text string) string {
	return rePunctRun().replaceAllFunc(text, func(c *captures) string {
		run := c.text(0)
		for _, mark := range []string{"?", "!", "."} {
			if strings.Contains(run, mark) {
				return mark
			}
		}
		return run[:1]
	})
}

const (
	shortSentence = 4 // words; it always ends with one "."
	shortFragment = 2 // words; inside of the text it ends with ","
)

// reSentenceDot is a dot that ends a sentence, unlike those of "U.S.A" and "3.5".
var reSentenceDot = lazy(`\.(\s+|$)`)

// countWords leaves out what has no letter or digit.
func countWords(text string) int {
	n := 0
	for _, w := range strings.Fields(text) {
		if strings.ContainsFunc(w, isAlphanumeric) {
			n++
		}
	}
	return n
}

// softenShortFragments puts a comma for the dot of one or two words, such as the
// number of a list, if more text comes after it. The model would stop dead there.
func softenShortFragments(text string) string {
	lastWord := strings.LastIndexFunc(text, isAlphanumeric)
	fragment := 0
	return reSentenceDot().replaceAllFunc(text, func(c *captures) string {
		n := countWords(text[fragment:c.start(0)])
		fragment = c.end(0)
		if 1 <= n && n <= shortFragment && lastWord >= fragment {
			return "," + c.text(1)
		}
		return c.text(0)
	})
}

// PuncNorm settles how text ends, as punc_norm of sea-g2p does: a sentence of up to
// four words ends with one dot, whatever it had, and a longer one gets a dot if it
// has none of ",.!?" there.
func PuncNorm(text string) string {
	text = strings.TrimRightFunc(strings.ToValidUTF8(text, "\ufffd"), unicode.IsSpace)
	if text == "" {
		return ""
	}
	text = strings.TrimRightFunc(softenShortFragments(text), unicode.IsSpace)
	if countWords(text) <= shortSentence {
		return strings.TrimRightFunc(text, func(r rune) bool {
			return unicode.IsSpace(r) || strings.ContainsRune(",.!?;:…‥․", r)
		}) + "."
	}
	if strings.ContainsRune(",.!?", rune(text[len(text)-1])) {
		return text
	}
	return text + "."
}
