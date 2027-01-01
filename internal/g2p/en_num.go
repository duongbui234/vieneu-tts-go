package g2p

import (
	"strconv"
	"strings"
)

// This file follows src/lang/vi/num2en.rs. A text that is all English has its
// numbers and symbols read in English before any Vietnamese stage sees it. Those
// then find no digits, so they need no English side of their own.

var (
	englishOnes = [20]string{"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
		"ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"}
	englishTens = [10]string{"", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"}
)

// readEnglishInt reads n, which is below 10 to the 15.
func readEnglishInt(n uint64) string {
	if n < 20 {
		return englishOnes[n]
	}
	var words []string
	for _, scale := range []struct {
		n    uint64
		name string
	}{{1e12, "trillion"}, {1e9, "billion"}, {1e6, "million"}, {1e3, "thousand"}, {100, "hundred"}} {
		if n >= scale.n {
			words = append(words, readEnglishInt(n/scale.n), scale.name)
			n %= scale.n
		}
	}
	if n >= 20 {
		words = append(words, englishTens[n/10])
		n %= 10
	}
	if n > 0 {
		words = append(words, englishOnes[n])
	}
	return strings.Join(words, " ")
}

// readEnglishDigits reads the digits of s one by one.
func readEnglishDigits(s string) string {
	var words []string
	for _, r := range s {
		if isDigit(r) {
			words = append(words, englishOnes[r-'0'])
		}
	}
	return strings.Join(words, " ")
}

// readEnglishNumber reads "1,234.5". A zero in front means that the digits are a
// code and no amount.
func readEnglishNumber(s string) string {
	s = strings.ReplaceAll(s, ",", "")
	if whole, fraction, ok := strings.Cut(s, "."); ok {
		words := "zero"
		if whole != "" {
			words = readEnglishNumber(whole)
		}
		if fraction != "" {
			words += " point " + readEnglishDigits(fraction)
		}
		return words
	}
	n, err := strconv.ParseUint(s, 10, 64)
	if err != nil || len(s) > 15 || len(s) > 1 && s[0] == '0' {
		return readEnglishDigits(s)
	}
	return readEnglishInt(n)
}

var reSandwich24 = lazy(`\b([a-z]+)([24])([a-z]+)\b`)

// expandSandwichDigits reads the digit of "text2text" and "sale4u" in English,
// whatever the language of the text.
func expandSandwichDigits(text string) string {
	if !strings.ContainsAny(text, "24") {
		return text
	}
	return reSandwich24().replaceAllFunc(text, func(c *captures) string {
		switch c.text(1) {
		case "sin", "cos", "tan", "cot", "log", "lg", "ln", "lim":
			return c.text(0) // a formula: cos2x
		}
		digit := "two"
		if c.text(2) == "4" {
			digit = "four"
		}
		// A single letter would get its Vietnamese name: "bê two bê".
		mark := func(s string) string {
			if len(s) == 1 {
				return enStart + s + enEnd
			}
			return s
		}
		return mark(c.text(1)) + " " + digit + " " + mark(c.text(3))
	})
}

var (
	reEnTime      = lazy(`\b(\d{1,2}):([0-5]\d)\b`)
	reEnPercent   = lazy(`(\d+(?:\.\d+)?)\s*%`)
	reEnDollar    = lazy(`\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)`)
	reEnUnit      = lazy(`(?i)\b(\d+(?:\.\d+)?)\s*(tb|gb|mb|kb|ghz|mhz|khz|hz|kg|km|cm|mm|ml|mah|dpi|fps|mph)\b`)
	reEnSlashNum  = lazy(`\b(\d{1,4})/(\d{1,4})\b`)
	reEnAlnum     = lazy(`\b[A-Za-z0-9]+\b`)
	reEnSubTokens = lazy(`[A-Za-z]+|\d+`)
	reEnNumber    = lazy(`\d+(?:,\d{3})*(?:\.\d+)?`)
	reEnMinus     = lazy(`(^|[\s(])-(\d)`)
	reEnPlus      = lazy(`\+\s*(\d)`)
	reEnInnerDot  = lazy(`([A-Za-z])\.([A-Za-z])`)
)

// englishUnits are the units of reEnUnit for one of them, and for many.
var englishUnits = map[string][2]string{
	"tb": {"terabyte", "terabytes"}, "gb": {"gigabyte", "gigabytes"},
	"mb": {"megabyte", "megabytes"}, "kb": {"kilobyte", "kilobytes"},
	"ghz": {"gigahertz", "gigahertz"}, "mhz": {"megahertz", "megahertz"},
	"khz": {"kilohertz", "kilohertz"}, "hz": {"hertz", "hertz"},
	"kg": {"kilogram", "kilograms"}, "km": {"kilometer", "kilometers"},
	"cm": {"centimeter", "centimeters"}, "mm": {"millimeter", "millimeters"},
	"ml": {"milliliter", "milliliters"}, "mah": {"milliamp hour", "milliamp hours"},
	"dpi": {"d p i", "d p i"}, "fps": {"f p s", "f p s"}, "mph": {"mile per hour", "mile per hour"},
}

// expandEnglish reads the numbers and symbols of an English text.
func expandEnglish(text string) string {
	text = reEnTime().replaceAllFunc(text, func(c *captures) string {
		hour, minute := readEnglishInt(uint64(toInt(c.text(1), 0))), toInt(c.text(2), 0)
		switch {
		case minute == 0:
			return hour + " o'clock"
		case minute < 10:
			return hour + " oh " + englishOnes[minute]
		default:
			return hour + " " + readEnglishInt(uint64(minute))
		}
	})
	text = reEnPercent().replaceAllFunc(text, func(c *captures) string {
		return readEnglishNumber(c.text(1)) + " percent"
	})
	text = reEnDollar().replaceAllFunc(text, func(c *captures) string {
		if c.text(1) == "1" {
			return "one dollar"
		}
		return readEnglishNumber(c.text(1)) + " dollars"
	})
	text = reEnUnit().replaceAllFunc(text, func(c *captures) string {
		names := englishUnits[toLower(c.text(2))]
		if c.text(1) == "1" {
			return "one " + names[0]
		}
		return readEnglishNumber(c.text(1)) + " " + names[1]
	})
	text = reEnSlashNum().replaceAllFunc(text, func(c *captures) string {
		return readEnglishNumber(c.text(1)) + " slash " + readEnglishNumber(c.text(2))
	})
	// What mixes letters and digits, such as 4K and 23H2, keeps its letters.
	text = reEnAlnum().replaceAllFunc(text, func(c *captures) string {
		token := c.text(0)
		if !strings.ContainsFunc(token, isDigit) || !strings.ContainsFunc(token, isASCIILetter) {
			return token
		}
		parts := reEnSubTokens().findAll(token)
		for i, p := range parts {
			if isDigit(rune(p[0])) {
				parts[i] = readEnglishNumber(p)
			}
		}
		return strings.Join(parts, " ")
	})
	text = reEnMinus().replaceAll(text, "${1}minus $2")
	text = reEnPlus().replaceAll(text, "plus $1")
	text = reEnNumber().replaceAllFunc(text, func(c *captures) string { return readEnglishNumber(c.text(0)) })
	// The dot of "TP.HCM", but not one at the end of a sentence. Matches cannot
	// overlap, so "A.B.C" takes two rounds.
	for range 3 {
		next := reEnInnerDot().replaceAll(text, "$1 dot $2")
		if next == text {
			break
		}
		text = next
	}
	text = strings.ReplaceAll(text, " & ", " and ")
	text = strings.ReplaceAll(text, " + ", " plus ")
	return strings.ReplaceAll(text, " = ", " equals ")
}
