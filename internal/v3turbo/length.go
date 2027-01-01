package v3turbo

import (
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"
)

// The model sometimes misses the end of a short text and goes on with made-up
// words, or stops too early. These bounds on the number of frames, of which 12.5
// make a second, tell such takes.

// markup matches what takes up no frames.
var markup = regexp.MustCompile(`<\|emotion_\d+\|>|</?en>`)

const (
	ipaVowels = "aeiouyæɐɑɒɔəɘɛɜɤɯɵøœʉʊʌɪɨɚɝᵻᵿ"
	cuePrefix = "<|emotion_"
)

// maxExpectedFrames returns the most frames that the phonemes should take. It is
// max_expected_frames of the official package.
func maxExpectedFrames(phonemes string) int {
	const (
		slack, perRune          = 24, 2
		oneSyllable, perExtra   = 13, 5
		maxSyllables, maxLength = 4, 24 // of a text whose syllables count, and of one of them
	)
	runes := utf8.RuneCountInString(markup.ReplaceAllString(phonemes, ""))
	frames := slack + perRune*runes
	if isCueOnly(phonemes) {
		return min(frames, oneSyllable)
	}
	if !strings.Contains(phonemes, cuePrefix) {
		if n := max(1, syllables(phonemes)); n <= maxSyllables && runes <= maxLength*n {
			frames = min(frames, oneSyllable+perExtra*(n-1))
		}
	}
	return frames
}

// minExpectedFrames returns the fewest frames that the phonemes should take. It
// is min_expected_frames of VieNeu-TTS-Rust.
func minExpectedFrames(phonemes string) int {
	n := syllables(phonemes)
	switch {
	case isCueOnly(phonemes):
		return 2
	case n == 0:
		return 1
	case n == 1:
		return 3
	}
	return max(4, n*3/2)
}

// isCueOnly reports whether there are only emotions and no words.
func isCueOnly(phonemes string) bool {
	return strings.Contains(phonemes, cuePrefix) &&
		strings.IndexFunc(markup.ReplaceAllString(phonemes, ""), unicode.IsLetter) < 0
}

// syllables estimates the number of syllables: groups of vowels that a consonant
// or a later stress mark separates, and at least one for each word.
func syllables(phonemes string) int {
	total := 0
	for _, word := range strings.Fields(markup.ReplaceAllString(phonemes, "")) {
		groups, inVowel, consonant := 0, false, true
		for _, r := range word {
			switch {
			case strings.ContainsRune(ipaVowels, r):
				if !inVowel && consonant {
					groups++
				}
				inVowel, consonant = true, false
			case r == 'ˈ' || r == 'ˌ':
				inVowel, consonant = false, consonant || groups > 0
			case r == 'ː' || unicode.IsDigit(r): // length and tone
				inVowel = false
			default:
				inVowel, consonant = false, true
			}
		}
		if strings.IndexFunc(word, unicode.IsLetter) >= 0 {
			total += max(1, groups)
		}
	}
	return total
}
