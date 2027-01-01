package g2p

import (
	"slices"
	"strings"
	"unicode"
)

// This file follows src/lang/vi/datestime.rs: dates and times of day.
//
// "1/8" is the first of August or one eighth. It is a date if a part starts with a
// zero ("01/8"), if one of dateLeadWords is right before it, or if one of
// dateKeywords is at most three words away. Otherwise it is a fraction.

var (
	reFullDate  = lazy(`(?<![a-zA-Z\d])(?<![a-zA-Z\d][.,])(\d{1,2})(\/|-|\.){1}(\d{1,2})(\/|-|\.){1}(\d{4})(?!\d|[.,]\d)`)
	reISODate   = lazy(`(?<![a-zA-Z\d])(?<![a-zA-Z\d][.,])(\d{4})-(\d{2})-(\d{2})(?!\d|[.,]\d)`)
	reISOTime   = lazy(`(\d{2})T(\d{2})|(\d{2})Z\b`)
	reDayMonth  = lazy(`(?<![a-zA-Z\d])(?<![a-zA-Z\d][.,])(\d{1,2})(\/|-){1}(\d{1,2})(?!\d|[.,]\d)`)
	reMonthYear = lazy(`(?<![a-zA-Z\d])(?<![a-zA-Z\d][.,])(\d{1,2})(\/|-|\.){1}(\d{4})(?!\d|[.,]\d)`)
	// "Q1/2025", "A5/2024".
	rePeriodYear = lazy(`(?i)\b([a-zA-Z]\d*)/(\d{4})\b`)
	// Before reMonthYear, which would take "quý 1/2025" for January.
	reQuarterYear = lazy(`(?i)\b(quý)\s+(\d{1,2}|IV|III|II|I)\s*/\s*(\d{4})\b`)
	// "từ 1/8 đến hết 31/8": the second date has no lead word of its own.
	reDateRange = lazy(`(?i)\b(từ|ngày|hôm)\s+(\d{1,2})/(\d{1,2})\s*(đến hết|đến|tới|-|–)\s*(\d{1,2})/(\d{1,2})\b`)
	// "ngày 30.4.75". Without the word it may be a version.
	reCuedShortYear = lazy(`(?i)(?<!\w)(ngày|hôm|sáng|trưa|chiều|tối|đêm|khuya)\s+(\d{1,2})([./])(\d{1,2})\3(\d{2})(?!\w)(?![.,/-]\d)`)

	reFullTime = lazy(`(?i)\b(\d+)(g|:|h)(\d{1,2})(p|:|m)(\d{1,2})(?:\s*(giây|s|g))?\b`)
	reTime     = lazy(`(?ix)
        \b(\d+)(g|h|:)(\d{1,2})(?:\s*(phút|p|m|giây|s|g))?\b(?![.,]\d)
    `)
	reHourContext = lazy(`(?i)\b(\d+)g\s*(sáng|trưa|chiều|tối|khuya)\b`)
	reAtHour      = lazy(`(?i)\blúc\s*(\d+)g\b`)
)

// numberWords are what a number in words can start with.
var numberWords = setOf(`không một hai ba bốn năm sáu bảy tám chín mười mươi mốt lăm tư trăm nghìn ngàn triệu tỷ`)

// A date that was read starts with "ngày", and the author may have written that as
// well. One of the two goes, but only before a number: "ngày ngày vẫn đông" has to
// stay.
var (
	reDoubleDay    = lazy(`(?i)\bngày\s+ngày\s+(\S+)`)
	reDoubleMonth  = lazy(`(?i)\btháng\s+tháng\s+(\S+)`)
	reDoubleYear   = lazy(`(?i)\bnăm\s+năm\s+(\S+)`)
	reDayAfterHom  = lazy(`(?i)\bhôm\s+ngày\s+(\S+)`)
	reDayAfterMung = lazy(`(?i)\b(mùng|mồng)\s+ngày\s+(\S+)`)
)

// keepOneLead puts lead for the words that re matches before its last group, if
// that is a number.
func keepOneLead(text string, re *regex, lead string) string {
	return re.replaceAllFunc(text, func(c *captures) string {
		if next := c.text(1); numberWords.has(toLower(next)) {
			return lead + " " + next
		}
		return c.text(0)
	})
}

func isValidDate(day, month int) bool {
	days := [13]int{0, 31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31}
	return 1 <= month && month <= 12 && 1 <= day && day <= days[month]
}

// readMonth reads month: April is "tháng tư", not "bốn".
func readMonth(month int) string {
	if month == 4 {
		return "tư"
	}
	return readInt(month)
}

func readDate(day, month int) string {
	return "ngày " + readInt(day) + " tháng " + readMonth(month)
}

// trimWord takes the marks off both ends of a word and lowers it.
func trimWord(word string) string {
	return toLower(strings.TrimFunc(word, func(r rune) bool { return !isAlphanumeric(r) }))
}

// maxWord is how many bytes of a word are looked at to find its ends. Some text of
// 10,000 characters is one word with a thousand dates in it.
const maxWord = 1000

// lastWord returns the last word of text and what is before it. Both are "" if there
// is none or if it is longer than maxWord.
func lastWord(text string) (rest, word string) {
	text = strings.TrimRightFunc(text, unicode.IsSpace)
	from := max(0, len(text)-maxWord)
	i := strings.LastIndexFunc(text[from:], unicode.IsSpace)
	if i < 0 {
		if from > 0 {
			return "", ""
		}
		return "", text
	}
	i += from
	_, n := nextRune(text, i)
	return text[:i], text[i+n:]
}

// firstWord is lastWord for the other end.
func firstWord(text string) (word, rest string) {
	text = strings.TrimLeftFunc(text, unicode.IsSpace)
	if i := strings.IndexFunc(text[:min(len(text), maxWord)], unicode.IsSpace); i >= 0 {
		return text[:i], text[i:]
	}
	if len(text) > maxWord {
		return "", ""
	}
	return text, ""
}

// wordBefore is the last word of text in lower case, without marks.
func wordBefore(text string) string {
	_, word := lastWord(text)
	return trimWord(word)
}

// contextWords returns up to three words of each side of a match in lower case.
func contextWords(c *captures) []string {
	var words []string
	add := func(w string) {
		words = append(words, toLower(strings.Trim(w, ",.!?;()[]{}")))
	}
	before, after, word := c.before(), c.after(), ""
	for range 3 {
		if before, word = lastWord(before); word != "" {
			add(word)
		}
		if word, after = firstWord(after); word != "" {
			add(word)
		}
	}
	return words
}

// countsTime reports whether the text after "5-7" makes it a number of days, weeks,
// months or years. "2-9 năm nay" is a date: this year's.
func countsTime(after string) bool {
	first, after := firstWord(after)
	unit := trimWord(first)
	switch unit {
	case "ngày", "tuần", "tháng", "năm":
	default:
		return false
	}
	if last, _ := lastRune(first, len(first)); !isAlphanumeric(last) {
		return true // the phrase ends here
	}
	next, _ := firstWord(after)
	switch next = trimWord(next); next {
	case "nay", "ngoái", "xưa", "đó", "ấy":
		return false
	case "":
		return true
	}
	return !isDigit(rune(next[0])) && !(unit == "năm" && numberWords.has(next))
}

var mathSigns = []string{"+", "-", "*", "x", "×", "/", "=", ">", "<", "≥", "≤", "≈", "±"}

func expandDates(text string) string {
	text = reCuedShortYear().replaceAllFunc(text, func(c *captures) string {
		day, month, year := toInt(c.text(2), 0), toInt(c.text(4), 0), toInt(c.text(5), 0)
		if !isValidDate(day, month) {
			return c.text(0)
		}
		// People write about 1930 to 1999 more than about 2030 to 2099.
		if year += 2000; year >= 2030 {
			year -= 100
		}
		return c.text(1) + " " + readDate(day, month) + " năm " + readInt(year)
	})
	text = reQuarterYear().replaceAllFunc(text, func(c *captures) string {
		quarter := c.text(2)
		if all(quarter, isDigit) {
			quarter = readNumber(quarter)
		} else {
			quarter = readInt(romanValue(toUpper(quarter)))
		}
		return "quý " + quarter + " năm " + readNumber(c.text(3))
	})
	text = reISOTime().replaceAllFunc(text, func(c *captures) string {
		if hour, ok := c.group(1); ok {
			return hour + " T " + c.text(2)
		}
		return c.text(3) + " Z "
	})
	text = reISODate().replaceAllFunc(text, func(c *captures) string {
		day, month := toInt(c.text(3), 0), toInt(c.text(2), 0)
		if !isValidDate(day, month) {
			return c.text(0)
		}
		return readDate(day, month) + " năm " + readNumber(c.text(1))
	})
	text = rePeriodYear().replaceAllFunc(text, func(c *captures) string {
		code, year := c.text(1), " "+readDecimals(c.text(2))
		if len(code) <= 2 && code[0]|0x20 == 'q' {
			if len(code) == 1 {
				return "quý" + year
			}
			return "quý " + readNumber(code[1:]) + year
		}
		return spellVietnamese(code) + year
	})
	text = reFullDate().replaceAllFunc(text, func(c *captures) string {
		day, month := toInt(c.text(1), 0), toInt(c.text(3), 0)
		if isValidDate(day, month) {
			return readDate(day, month) + " năm " + readNumber(c.text(5))
		}
		// All of it, or else the next rule makes a month of the rest.
		return " " + readNumber(c.text(1)) + " trên " + readNumber(c.text(3)) + " trên " + readNumber(c.text(5)) + " "
	})
	text = reMonthYear().replaceAllFunc(text, func(c *captures) string {
		month, year := toInt(c.text(1), 0), toInt(c.text(3), 0)
		if month < 1 || month > 12 || year > 2500 {
			return c.text(0)
		}
		// "1.2345" may be a decimal. It is a month near our time, or after "tháng".
		if c.text(2) == "." && (year < 1900 || year > 2100) {
			before, word := c.before(), ""
			for before != "" && word == "" {
				before, word = lastWord(before)
				word = trimWord(word)
			}
			if word != "tháng" {
				return c.text(0)
			}
		}
		return "tháng " + readMonth(month) + " năm " + readInt(year)
	})
	text = reDateRange().replaceAllFunc(text, func(c *captures) string {
		day1, month1 := toInt(c.text(2), 0), toInt(c.text(3), 0)
		day2, month2 := toInt(c.text(5), 0), toInt(c.text(6), 0)
		if !isValidDate(day1, month1) || !isValidDate(day2, month2) {
			return c.text(0)
		}
		return c.text(1) + " " + readDate(day1, month1) + " " + c.text(4) + " " + readDate(day2, month2)
	})
	text = reDayMonth().replaceAllFunc(text, readDayMonth)

	text = keepOneLead(text, reDoubleDay(), "ngày")
	text = keepOneLead(text, reDoubleMonth(), "tháng")
	text = keepOneLead(text, reDoubleYear(), "năm")
	text = keepOneLead(text, reDayAfterHom(), "hôm")
	return reDayAfterMung().replaceAllFunc(text, func(c *captures) string {
		if next := c.text(2); numberWords.has(toLower(next)) {
			return c.text(1) + " " + next
		}
		return c.text(0)
	})
}

// readDayMonth reads "d/m" and "d-m": a date, a fraction or a range.
func readDayMonth(c *captures) string {
	first, second, dash := c.text(1), c.text(3), c.text(2) == "-"
	day, month := toInt(first, 0), toInt(second, 0)
	isDate := isValidDate(day, month)
	hasZero := len(first) > 1 && first[0] == '0' || len(second) > 1 && second[0] == '0'
	if isDate && hasZero {
		return readDate(day, month)
	}

	lead := wordBefore(c.before())
	if dash && day < month && countsTime(c.after()) {
		switch lead {
		case "ngày", "hôm", "mùng", "mồng", "lễ", "dịp", "tết":
		default:
			return readNumber(first) + " đến " + readNumber(second)
		}
	}
	if isDate && dateLeadWords.has(lead) {
		return readDate(day, month)
	}
	words := contextWords(c)
	if isDate && slices.ContainsFunc(words, dateKeywords.has) {
		return readDate(day, month)
	}
	isMath := slices.ContainsFunc(words, func(w string) bool {
		return mathKeywords.has(w) || slices.Contains(mathSigns, w)
	})
	if !isMath && !isDate && first[0] != '0' && second[0] != '0' {
		return c.text(0)
	}
	if dash && !isMath {
		return readNumber(first) + " đến " + readNumber(second)
	}
	return readNumber(first) + " trên " + readNumber(second)
}

// withoutZeros is a number of a time without its leading zeros.
func withoutZeros(digits string) string {
	if digits = strings.TrimLeft(digits, "0"); digits == "" {
		return "0"
	}
	return digits
}

func expandTimes(text string) string {
	text = reFullTime().replaceAllFunc(text, func(c *captures) string {
		hour, minute, second := c.text(1), c.text(3), c.text(5)
		if c.text(2) == ":" && c.text(4) == ":" && (len(minute) != 2 || len(second) != 2) {
			return c.text(0) // a ratio: 1:2:3
		}
		return readNumber(withoutZeros(hour)) + " giờ " + readNumber(withoutZeros(minute)) + " phút " +
			readNumber(withoutZeros(second)) + " giây"
	})
	text = reTime().replaceAllFunc(text, func(c *captures) string {
		hour, separator, minute := c.text(1), c.text(2), c.text(3)
		if _, hasUnit := c.group(4); !hasUnit {
			// "1:5" is a ratio, and "2H2" comes from a formula.
			if separator == ":" && len(minute) != 2 || separator != ":" && len(minute) == 1 {
				return c.text(0)
			}
		}
		if m := toInt(minute, -1); m < 0 || m >= 60 {
			return c.text(0)
		}
		if separator == ":" && toInt(hour, -1) >= 24 {
			return readNumber(hour) + " phút " + readNumber(withoutZeros(minute)) + " giây"
		}
		return readNumber(withoutZeros(hour)) + " giờ " + readNumber(withoutZeros(minute)) + " phút"
	})
	text = reHourContext().replaceAllFunc(text, func(c *captures) string {
		return readNumber(c.text(1)) + " giờ " + c.text(2)
	})
	return reAtHour().replaceAllFunc(text, func(c *captures) string {
		return "lúc " + readNumber(c.text(1)) + " giờ"
	})
}
