package g2p

import (
	"strconv"
	"strings"
	"sync"
	"unicode"
)

// This file follows src/lang/vi/misc.rs: symbols, acronyms, Roman numerals, number
// plates, codes and single letters.

// enStart and enEnd are around what G2P has to read in English. They are words of
// their own until the last stage, which makes <en> and </en> of them.
const (
	enStart = "__start_en__"
	enEnd   = "__end_en__"
)

// letterName returns how r is read, or r in lower case if it is no letter of the
// Vietnamese or the English alphabet.
func letterName(r rune) string {
	lower := toLower(string(r))
	if name, ok := letterNames[lower]; ok {
		return name
	}
	return lower
}

// spellVietnamese reads word letter by letter and digit by digit: "ST120K" is "ét
// tê một hai không ca".
func spellVietnamese(word string) string {
	var names []string
	for _, r := range word {
		switch {
		case isDigit(r):
			names = append(names, digitNames[r-'0'])
		case isAlphanumeric(r):
			names = append(names, letterName(r))
		}
	}
	return strings.Join(names, " ")
}

// spellEnglish puts spaces between the letters of word and marks them as English.
func spellEnglish(word string) string {
	return enStart + spaceOut(toLower(word)) + enEnd
}

// spaceOut puts a space between all characters of s.
func spaceOut(s string) string { return strings.Join(strings.Split(s, ""), " ") }

var (
	// "51H-123.45", "59X1-12345", "51M-234".
	rePlate = lazy(`\b(\d{2})([A-Z]{1,2}\d?)\s*[-–]\s*(\d{3}\.\d{2}|\d{2,5})\b`)
	// "biển số 51H" is a plate by its first word. "51h" alone is a time.
	rePlateStart = lazy(`\b([Bb]iển(?:\s+số|\s+kiểm\s+soát)?|BKS)\s+(\d{2})([A-Z]{1,2}\d?)\b`)
	// "ABC-1234". With two digits it is rather a name: "COVID-19", "U-17".
	reCode        = lazy(`\b([A-Z]{2,6})-(\d{3,6})\b`)
	reHashNumber  = lazy(`#(\d{3,8})\b`)
	reSwitchboard = lazy(`(?i)\b(tổng đài|hotline|đầu số)\s+(\d{3,8}(?:\.\d{2,6})*)\b`)
)

// expandCodes reads plates and codes figure by figure.
func expandCodes(text string) string {
	text = rePlate().replaceAllFunc(text, func(c *captures) string {
		var tail []string
		for _, r := range c.text(3) {
			if r == '.' {
				tail = append(tail, "chấm")
			} else {
				tail = append(tail, readDigits(string(r)))
			}
		}
		return readNumber(c.text(1)) + " " + spellVietnamese(c.text(2)) + " " + strings.Join(tail, " ")
	})
	text = rePlateStart().replaceAllFunc(text, func(c *captures) string {
		return c.text(1) + " " + readNumber(c.text(2)) + " " + spellVietnamese(c.text(3))
	})
	text = reCode().replaceAllFunc(text, readCode)
	text = reHashNumber().replaceAllFunc(text, func(c *captures) string { return readDigits(c.text(1)) })
	return reSwitchboard().replaceAllFunc(text, readCode)
}

func readCode(c *captures) string { return c.text(1) + " " + readDigits(c.text(2)) }

var (
	// Only capitals: "di", "vi" and "li" are Vietnamese words.
	reRoman = lazy(`\b(?=[IVXLCDM]{2,})(?:M{0,4}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3}))(?<=[IVXLCDM])\b`)
	// "II. Về ...", and group 4 is how the heading starts.
	reRomanHeading = lazy(`(?m)^([ \t]*)([IVXLCDM]+)(\.[ \t]+)(?=(\p{Lu}+))`)
	reRomanLetter  = lazy(`\b[IVX]\b(?!['’])`)
)

// romanValue returns the value of a Roman numeral in capitals. Other characters
// count as zero.
func romanValue(s string) int {
	value, last := 0, 0
	for i := len(s) - 1; i >= 0; i-- {
		n := 0
		switch s[i] {
		case 'I':
			n = 1
		case 'V':
			n = 5
		case 'X':
			n = 10
		case 'L':
			n = 50
		case 'C':
			n = 100
		case 'D':
			n = 500
		case 'M':
			n = 1000
		}
		if n < last {
			value -= n
		} else {
			value += n
		}
		last = n
	}
	return value
}

func expandRoman(text string) string {
	text = reRomanHeading().replaceAllFunc(text, func(c *captures) string {
		// "C. Mác" and "V. Nguyễn" are names: no section has the number 100, and after a
		// single letter the heading has to be in capitals.
		value := romanValue(c.text(2))
		if value > 30 || len(c.text(2)) == 1 && len([]rune(c.text(4))) < 2 {
			return c.text(0)
		}
		return c.text(1) + readInt(value) + c.text(3)
	})
	text = reRoman().replaceAllFunc(text, func(c *captures) string {
		if !romanKeywords.has(wordBefore(c.before())) {
			return c.text(0)
		}
		return " " + readInt(romanValue(c.text(0))) + " "
	})
	return reRomanLetter().replaceAllFunc(text, func(c *captures) string {
		if !romanKeywords.has(wordBefore(c.before())) {
			return c.text(0)
		}
		return readInt(romanValue(c.text(0)))
	})
}

var (
	// A size needs its word in front. Without it, M and L are units or letters.
	reSize         = lazy(`(?i)\b(size|cỡ)\s+((?:xxxl|xxl|xl|xs|[sml])(?:\s*/\s*(?:xxxl|xxl|xl|xs|[sml]))*)\b`)
	reLetterWord   = lazy(`(?i)(chữ|chữ cái|kí tự|ký tự)\s+(['"]?)([a-z])(['"]?)\b`)
	reNumberLetter = lazy(`\b(\d+)([a-zA-Z])\b`)
	reLetterNumber = lazy(`\b([a-zA-Z])(\d+)\b`)
	// Not the "I" of "I'm", which G2P looks up with the rest.
	reLoneLetter = lazy(`(?<![\''])\b([a-zA-Z])(?!['’]\w)\b(\.?)`)
)

// expandSizes reads "size M/L".
func expandSizes(text string, english bool) string {
	return reSize().replaceAllFunc(text, func(c *captures) string {
		out := c.text(1)
		for _, size := range strings.Split(c.text(2), "/") {
			if size = strings.TrimSpace(size); english {
				out += " " + spellEnglish(size)
			} else {
				out += " " + spellVietnamese(size)
			}
		}
		return out
	})
}

// expandLoneLetters reads what is left of single letters. The dot after a capital
// abbreviates a name ("R. Nguyễn") and goes, unless the text ends there.
func expandLoneLetters(text string) string {
	end := len(strings.TrimRightFunc(text, unicode.IsSpace))
	return reLoneLetter().replaceAllFunc(text, func(c *captures) string {
		letter, dot := c.text(1), c.text(2)
		if letter[0] <= 'Z' && c.end(0) < end {
			dot = ""
		}
		return " " + letterNames[toLower(letter)] + dot + " "
	})
}

var (
	// T2 to T7 and CN are weekdays after a word of time. "Model T2" is none.
	reWeekday = lazy(`(?i)\b(sáng|trưa|chiều|tối|đêm|hôm|ngày|từ|đến|tới|vào|mỗi|hằng|nghỉ)\s+(?:T([2-7])|CN)\b`)
	// And after another weekday: "thứ hai, T4 và CN".
	reNextWeekday = lazy(`(thứ (?:hai|ba|tư|năm|sáu|bảy))(\s*(?:,|và|-|–|đến|tới)\s*)(?:T([2-7])|CN)\b`)
)

func weekday(digit string) string {
	if digit == "" {
		return "chủ nhật"
	}
	return [...]string{"thứ hai", "thứ ba", "thứ tư", "thứ năm", "thứ sáu", "thứ bảy"}[digit[0]-'2']
}

func expandWeekdays(text string) string {
	if !strings.Contains(text, "T") && !strings.Contains(text, "CN") {
		return text
	}
	text = reWeekday().replaceAllFunc(text, func(c *captures) string {
		return c.text(1) + " " + weekday(c.text(2))
	})
	for range 6 { // one round for each weekday of a list
		next := reNextWeekday().replaceAllFunc(text, func(c *captures) string {
			return c.text(1) + c.text(2) + weekday(c.text(3))
		})
		if next == text {
			break
		}
		text = next
	}
	return text
}

var reAddress = lazy(`(?i)\bđ/c\b`)

// expandAbbreviations reads the abbreviations that hold a slash or a dot, before
// the stages that read those. Upstream takes "v.v" and "v/v" in the random order of
// a hash map, which shows in "v.v/v" alone.
func expandAbbreviations(text string) string {
	text = reAddress().replaceAll(text, "địa chỉ")
	text = strings.ReplaceAll(text, "v.v", " vân vân")
	return strings.ReplaceAll(text, "v/v", " về việc")
}

// How an acronym is read.
type acronymKind int

const (
	unknownAcronym acronymKind = iota
	replacedAcronym
	wordAcronym
	englishAcronym
	vietnameseAcronym
)

// kindOfAcronym looks word up in the tables. The first one that has it counts.
func kindOfAcronym(word string) acronymKind {
	_, isExpansion := expansions[word]
	_, isFixed := fixedReadings[word]
	switch {
	case isExpansion || isFixed:
		return replacedAcronym
	case wordAcronyms.has(word):
		return wordAcronym
	case englishAcronyms.has(word):
		return englishAcronym
	case vietnameseAcronyms.has(word):
		return vietnameseAcronym
	}
	return unknownAcronym
}

// replacement returns what stands for an abbreviation, or word itself.
func replacement(word string) string {
	if s, ok := expansions[word]; ok {
		return s
	}
	if s, ok := fixedReadings[word]; ok {
		return s
	}
	return word
}

// replaced returns the abbreviations that have a replacement.
func replaced() []string {
	var words []string
	for word := range expansions {
		words = append(words, word)
	}
	for word := range fixedReadings {
		if _, ok := expansions[word]; !ok {
			words = append(words, word)
		}
	}
	return longestFirst(words)
}

var reReplaced = sync.OnceValue(func() *regex {
	words := replaced()
	for i, w := range words {
		words[i] = `\b` + quoteMeta(w) + `\b`
	}
	return mustCompile(strings.Join(words, "|"))
})

var (
	// Two or more capitals, each of them with up to one small letter and digits. Small
	// letters may follow a digit ("HbA1c"), but no others ("HaNoi" is a name).
	reAcronym = lazy(`\b(?=[A-ZĐĂÂÊÔƠƯa-zĐĂÂÊÔƠƯ0-9]*[A-ZĐĂÂÊÔƠƯ])(?:[A-ZĐĂÂÊÔƠƯ][a-zđăâêôơư]?\d*){2,}(?:(?<=\d)[a-zđăâêôơư]+)?\b`)
	// Headings end with a line break and not with a dot.
	reSentenceEnd = lazy(`([.!?]+(?:\s+|$)|\n+)`)
)

// expandAcronyms spells the acronyms of each sentence that is not all in capitals.
// A heading in capitals is ordinary Vietnamese.
func (s sentence) expandAcronyms(text string) string {
	var b strings.Builder
	last := 0
	reSentenceEnd().each(text, func(c *captures) bool {
		b.WriteString(s.expandAcronymsOf(text[last:c.start(0)]))
		b.WriteString(c.text(0))
		last = c.end(0)
		return true
	})
	b.WriteString(s.expandAcronymsOf(text[last:]))
	return b.String()
}

func (s sentence) expandAcronymsOf(text string) string {
	if isAllCaps(text) {
		return text
	}
	return reAcronym().replaceAllFunc(text, func(c *captures) string { return s.readAcronym(c.text(0)) })
}

// isAllCaps leaves out words without a letter: "CHƯƠNG 4" is all in capitals. What
// mixes letters and digits is a formula or code: "CO2" is not.
func isAllCaps(text string) bool {
	found := false
	for _, word := range strings.Fields(text) {
		if !strings.ContainsFunc(word, isAlphabetic) {
			continue
		}
		found = true
		if strings.ContainsFunc(word, func(r rune) bool { return isNumeric(r) || isAlphabetic(r) && !isUpper(r) }) {
			return false
		}
	}
	return found
}

// readAcronym reads a match of reAcronym.
func (s sentence) readAcronym(word string) string {
	switch kindOfAcronym(word) {
	case wordAcronym:
		return markLetters(toLower(word))
	case englishAcronym:
		return spellEnglish(word)
	case vietnameseAcronym:
		if s.english {
			return spellEnglish(word)
		}
		return spellVietnamese(word)
	case replacedAcronym:
		// That was done before, unless the text is English. There "VN" is no word.
	}

	lower := toLower(word)
	isMixed := strings.ContainsFunc(word, isLower)
	isVietnamese := strings.ContainsFunc(word, func(r rune) bool { return isNotASCII(r) && isAlphabetic(r) })
	switch {
	case isVietnamese && isSyllable(lower):
		return lower // "CHƯƠNG", but not "ĐKVĐ"
	case isVietnamese || isMixed:
		// Here, and only here, upstream leaves out the digits of other scripts.
		return spellVietnamese(strings.Map(func(r rune) rune {
			if isNotASCII(r) && !isAlphabetic(r) {
				return -1
			}
			return r
		}, word))
	case isSyllable(lower) && s.dict.hasVietnamese(lower):
		return lower // "HO"
	case !s.english || strings.ContainsFunc(word, isDigit):
		return spellVietnamese(word)
	case s.dict.hasEnglish(lower):
		return lower // the dictionary knows how to say "json", and also "sql"
	}
	return spellEnglish(word)
}

const viVowels = "aáàảãạăắằẳẵặâấầẩẫậeéèẻẽẹêếềểễệiíìỉĩịoóòỏõọôốồổỗộơớờởỡợuúùủũụưứừửữựyýỳỷỹỵ"

var viVowelSet = sync.OnceValue(func() *runeSet { return runesOf(viVowels) })

// isSyllable reports whether word, in lower case, can be a Vietnamese syllable: a
// start, vowels and an end. It says no when in doubt, because an acronym that is
// spelled does less harm than one that is read as a word.
func isSyllable(word string) bool {
	if word == "" || !all(word, isAlphabetic) {
		return false
	}
	startsWithVowel := func(s string) bool {
		r, n := nextRune(s, 0)
		return n > 0 && viVowelSet().contains(r)
	}
	for _, start := range []string{"ngh", "ng", "nh", "ch", "gh", "gi", "kh", "ph", "th", "tr", "qu",
		"b", "c", "d", "đ", "g", "h", "k", "l", "m", "n", "p", "q", "r", "s", "t", "v", "x"} {
		if rest, ok := strings.CutPrefix(word, start); ok && startsWithVowel(rest) {
			word = rest
			break
		}
	}
	if !startsWithVowel(word) {
		return false
	}
	switch strings.TrimLeftFunc(word, viVowelSet().contains) {
	case "", "c", "ch", "m", "n", "ng", "nh", "p", "t":
		return true
	}
	return false
}

var reEnglishPair = lazy(`(?i)\b([a-z]{1,4})\s*&\s*([a-z]{1,4})\b`)

// expandEnglishPairs reads "R&D". In "A & B" the sign stays and is read "và".
func expandEnglishPairs(text string) string {
	return reEnglishPair().replaceAllFunc(text, func(c *captures) string {
		left, right := c.text(1), c.text(2)
		if !englishPairs.has(toUpper(left + right)) {
			return c.text(0)
		}
		return " " + markLetters(spaceOut(toLower(left))+" and "+spaceOut(toLower(right))) + " "
	})
}

func expandSymbols(text string) string {
	text = strings.ReplaceAll(text, "<>", " khác ")
	var b strings.Builder
	b.Grow(len(text))
	for _, r := range text {
		if r < 0x80 && (isASCIIAlphanumeric(r) || r == ' ') {
			b.WriteByte(byte(r))
			continue
		}
		name, ok := symbols[r]
		if !ok {
			name, ok = superscripts[r]
		}
		if !ok {
			name, ok = subscripts[r]
		}
		if ok {
			b.WriteString(name)
		} else {
			b.WriteRune(r)
		}
	}
	return b.String()
}

var (
	// "f'" and "y''", and after a number: 5' and 5".
	rePrime       = lazy(`(\b[a-zA-Z0-9])(['\u2019]+)(?!\w)`)
	reNumberPrime = lazy(`(?<=\d)(['\u2019]+|[\x22\u201D])`)
)

func expandPrimes(text string) string {
	text = rePrime().replaceAllFunc(text, func(c *captures) string {
		return spellVietnamese(c.text(1)) + strings.Repeat(" phẩy", len([]rune(c.text(2))))
	})
	return reNumberPrime().replaceAllFunc(text, func(c *captures) string {
		if c.text(1) == "'" {
			return " phẩy "
		}
		return " phẩy phẩy "
	})
}

var (
	reCelsiusBelow    = lazy(`(?i)-(\d+(?:[.,]\d+)?)\s*°\s*c\b`)
	reFahrenheitBelow = lazy(`(?i)-(\d+(?:[.,]\d+)?)\s*°\s*f\b`)
	reCelsius         = lazy(`(?i)(\d+(?:[.,]\d+)?)\s*°\s*c\b`)
	reFahrenheit      = lazy(`(?i)(\d+(?:[.,]\d+)?)\s*°\s*f\b`)
)

func expandTemperatures(text string) string {
	if !strings.Contains(text, "°") {
		return text
	}
	text = reCelsiusBelow().replaceAll(text, "âm $1 độ xê")
	text = reFahrenheitBelow().replaceAll(text, "âm $1 độ ép")
	text = reCelsius().replaceAll(text, "$1 độ xê")
	text = reFahrenheit().replaceAll(text, "$1 độ ép")
	return strings.ReplaceAll(text, "°", " độ ")
}

var (
	// The dot after a title is no end of a sentence: "TS. Nguyễn".
	reTitle    = lazy(`\b(TS|GS|BS|ThS|PGS|KS|ĐH)\.\s+(?=\p{Lu})`)
	reDistrict = lazy(`\bQ\.\s*(?=\d|\p{Lu}\p{Ll})`)
	reWard     = lazy(`\bP\.\s*(?=\d|\p{Lu}\p{Ll})`)
	// Not the columns of a table: "| cột |".
	reAbsolute     = lazy(`\|(\S(?:[^|]*\S)?)\|`)
	reDomainSuffix = lazy(`(?i)\.(com|vn|net|org|edu|gov|io|biz|info)\b`)
	reUnitPower    = lazy(`\b([a-zA-Z]+)\^([-+]?\d+)\b`)
	reQuotes       = lazy(`[“”„]`)
	reQuotesAtEdge = lazy(`(^|[\s.,!?;:])[\u2018\u2019']+|[\u2018\u2019']+($|[\s.,!?;:])`)
	reBrackets     = lazy(`[\(\[\{]\s*(.*?)\s*[\)\]\}]`)
	reLoneBrackets = lazy(`[\[\]\(\)\{\}]`)
	reVersion      = lazy(`(?<![-\u2013\u2014])\b(\d+(?:\.\d+){2,})\b`)
	reLongRatio    = lazy(`(?<![.,\d:])\d+(?::\d+){2,}(?![\d:])(?![.,]\d)`)
	reRatio        = lazy(`(?<![.,\d])\b(\d+):(\d+(?:\.\d+)?)\b(?!\d)(?![.,]\d)`)
	reColons       = lazy(`[:;]`)
	// What no stage has read becomes a space here. So a symbol without a reading is
	// lost without a word.
	reUnread = lazy(`[^a-zA-Z0-9\s` + viLetters + `.,!?_\'\'-]`)
)

// expandOthers reads the symbols, acronyms and codes that are left.
func (s sentence) expandOthers(text string) string {
	text = reTitle().replaceAll(text, "$1 ")
	if !s.english {
		text = reDistrict().replaceAll(text, "quận ")
		text = reWard().replaceAll(text, "phường ")
	}
	text = reAbsolute().replaceAll(text, " giá trị tuyệt đối của $1 ")
	if !s.english {
		text = reReplaced().replaceAllFunc(text, func(c *captures) string { return replacement(c.text(0)) })
	}
	text = expandSlashes(text)
	text = reDomainSuffix().replaceAllFunc(text, func(c *captures) string {
		return " chấm " + domainSuffixes[toLower(c.text(1))] + " "
	})
	text = expandRoman(text)
	text = reLetterWord().replaceAllFunc(text, func(c *captures) string {
		return c.text(1) + " " + letterOr(c.text(3)) + " "
	})
	text = reNumberLetter().replaceAllFunc(text, func(c *captures) string {
		return c.text(1) + " " + letterOr(c.text(2))
	})
	text = reLetterNumber().replaceAllFunc(text, func(c *captures) string {
		return letterOr(c.text(1)) + " " + readNumber(c.text(2))
	})
	text = expandPrimes(text)
	text = reUnitPower().replaceAllFunc(text, func(c *captures) string {
		base, lower := c.text(1), toLower(c.text(1))
		if name, ok := measureUnits[lower]; ok {
			base = name
		} else if name, ok := currencyUnits[lower]; ok {
			base = name
		}
		return " " + base + " mũ " + readExponent(c.text(2)) + " "
	})
	text = reQuotes().replaceAll(text, "")
	text = reQuotesAtEdge().replaceAll(text, "$1 $2")
	text = expandEnglishPairs(text)
	text = expandSymbols(text)
	text = reBrackets().replaceAll(text, ", $1, ")
	text = reLoneBrackets().replaceAll(text, " ")
	text = expandTemperatures(text)
	text = s.expandAcronyms(text)

	text = reVersion().replaceAllFunc(text, func(c *captures) string {
		parts := strings.Split(c.text(1), ".")
		for i, part := range parts {
			parts[i] = readEachDigit(part)
		}
		return strings.Join(parts, " chấm ")
	})
	text = reLongRatio().replaceAllFunc(text, func(c *captures) string {
		parts := strings.Split(c.text(0), ":")
		for i, part := range parts {
			parts[i] = readNumber(part)
		}
		return " " + strings.Join(parts, " trên ") + " "
	})
	text = reRatio().replaceAllFunc(text, func(c *captures) string {
		left, right := c.text(1), c.text(2)
		n, err := strconv.ParseUint(left, 10, 64)
		if (err != nil || n < 1000) && !strings.Contains(right, ".") {
			return " " + left + " trên " + right + " "
		}
		return left + ", " + right // "9001:2015", "1:2.5"
	})
	text = reColons().replaceAll(text, ", ")
	return reUnread().replaceAll(text, " ")
}

// readEachDigit reads digits one by one and keeps what is no digit.
func readEachDigit(s string) string {
	parts := strings.Split(s, "")
	for i, r := range parts {
		parts[i] = readDigits(r)
	}
	return strings.Join(parts, " ")
}
