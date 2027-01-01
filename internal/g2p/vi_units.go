package g2p

import (
	"maps"
	"slices"
	"strings"
	"sync"
	"unicode/utf8"
)

// This file follows src/lang/vi/units.rs: units and currencies.
//
// A single capital after a number ("căn hộ 51M", "lớp 12B") is a code and is
// spelled. It is a unit only after a decimal ("1.5L"), or as litres after a
// container ("chai 2L"). W is always watts. G, M, B and K never are units. Lower
// case always means the unit: "24h", "30m".

// readScientific reads "1.5e-3".
func readScientific(number string) string {
	base, exponent, _ := strings.Cut(toLower(number), "e")
	words := ""
	if i := strings.IndexByte(base, '.'); i >= 0 {
		words = readParts(base[:i], " chấm ", base[i+1:])
	} else if whole, fraction, ok := strings.Cut(base, ","); ok {
		words = readParts(whole, " phẩy ", fraction)
	} else {
		words = readNumber(base)
	}
	return words + " nhân mười mũ " + readExponent(exponent)
}

// readExponent reads a power with its sign.
func readExponent(s string) string {
	s = strings.ReplaceAll(s, "+", "")
	if digits, ok := strings.CutPrefix(s, "-"); ok {
		return "trừ " + readNumber(digits)
	}
	return readNumber(s)
}

// readParts reads a decimal without the zeros at its end.
func readParts(whole, mark, fraction string) string {
	if fraction = strings.TrimRight(fraction, "0"); fraction == "" {
		return readNumber(whole)
	}
	return readNumber(whole) + mark + readDecimals(fraction)
}

// readMeasure reads a number with dots and commas in front of a unit. Of both, the
// last one is the decimal mark. Of one kind, it separates thousands if there are
// several or if three digits follow.
func readMeasure(number string) string {
	dot, comma := strings.LastIndexByte(number, '.'), strings.LastIndexByte(number, ',')
	mark, word := ",", " phẩy "
	switch {
	case dot < 0 && comma < 0:
		return readNumber(number)
	case dot >= 0 && comma >= 0:
		other := "."
		if dot > comma {
			mark, other = ".", ","
		}
		number = strings.ReplaceAll(number, other, "")
		parts := strings.Split(number, mark)
		return readParts(parts[0], word, parts[1])
	case dot >= 0:
		mark, word = ".", " chấm "
	}
	parts := strings.Split(number, mark)
	if len(parts) > 2 || len(parts[1]) == 3 {
		return readNumber(strings.Join(parts, ""))
	}
	return readParts(parts[0], word, parts[1])
}

// unitNames are all units and currencies by their lower-case form.
var unitNames = sync.OnceValue(func() map[string]string {
	names := map[string]string{}
	for _, table := range []map[string]string{measureUnits, currencyUnits} {
		for unit, name := range table {
			if unit != "%" {
				names[toLower(unit)] = name
			}
		}
	}
	return names
})

// unitName returns how unit is read, or unit itself.
func unitName(unit string) string {
	if name, ok := unitNames()[toLower(unit)]; ok {
		return name
	}
	return unit
}

// longestFirst sorts words so that a pattern of them in turns tries the longest
// one first. Upstream leaves words of one length in the random order of its hash
// map. That makes no difference, as two of them never match the same text.
func longestFirst(words []string) []string {
	slices.SortFunc(words, func(a, b string) int {
		if len(a) != len(b) {
			return len(b) - len(a)
		}
		return strings.Compare(a, b)
	})
	return words
}

// anyOf is the pattern of any of words.
func anyOf(words []string) string {
	quoted := make([]string, len(words))
	for i, w := range words {
		quoted[i] = quoteMeta(w)
	}
	return strings.Join(quoted, "|")
}

const (
	numberPattern = `(\d+(?:[.,]\d+)*)`
	scalePattern  = `(?:\s*(tỷ|triệu|nghìn|ngàn))?`
)

var (
	reCompoundUnit = lazy(`(?i)\b` + numberPattern + `?\s*([a-zμµ²³°]+)/([a-zμµ²³°0-9]+)\b`)
	reUnit         = sync.OnceValue(func() *regex {
		units := slices.Collect(maps.Keys(measureUnits))
		for unit := range currencyUnits {
			if unit != "%" {
				units = append(units, unit)
			}
		}
		return mustCompile(`(?i)(?<![a-zA-Z\d.,])` + numberPattern + scalePattern + `\s*(` + anyOf(longestFirst(units)) + `)\b`)
	})
	// These are clear without a number too.
	reLoneUnit = lazy(`(?i)(?<![\d.,])\b(km|cm|mm|kg|mg|usd|vnd|ph|mmhg|cmh2o)\b`)
	// "$5M" is millions, but the "m" of "₩1000 mỗi" is none.
	reCurrencyBefore   = lazy(`(?i)([$€¥£₩₫])\s*` + numberPattern + scalePattern + `(?:([MBK])\b)?`)
	reCurrencyAfter    = lazy(`(?i)` + numberPattern + scalePattern + `([$€¥£₩₫])`)
	rePercent          = lazy(`(?i)` + numberPattern + `\s*%`)
	reEnglishThousands = lazy(`(?i)\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b`)
	rePowerOfTen       = lazy(`(?i)\b(\d+(?:[.,]\d+)?)\s*[x*×]\s*10\^([-+]?\d+)\b`)
	reScientific       = lazy(`(?i)([-\u2013\u2014])?(\d+(?:[.,]\d+)?e[+-]?\d+)`)
	// "1m75" and "1m8", but not "1M" and not the area of "1m2".
	reHeight = lazy(`(?<![\d.,a-zA-Z])(\d{1,2})m(\d{2}|[01456789])(?!\d|[.,]\d)`)
	// "1kg2": one kilogram and two hundred grams.
	reWeight = lazy(`(?<![\d.,a-zA-Z])(\d{1,2})kg(\d{1,2})(?!\d|[.,]\d)`)
)

func expandHeightAndWeight(text string) string {
	read := func(unit string) func(*captures) string {
		return func(c *captures) string {
			return " " + readNumber(c.text(1)) + unit + readNumber(c.text(2)) + " "
		}
	}
	text = reWeight().replaceAllFunc(text, read(" ki lô gam "))
	return reHeight().replaceAllFunc(text, read(" mét "))
}

// containerWords make litres of the L in "chai 2L".
var containerWords = setOf(`chai bình thùng can xô bồn két lu ấm nồi tích chứa đựng đổ uống`)

// readPrice joins what it is given and leaves out a scale that is not there.
func readPrice(number, scale, unit string) string {
	words := readMeasure(number) + " " + scale + " " + unit
	return strings.TrimSpace(strings.ReplaceAll(words, "  ", " "))
}

// expandUnits reads units and currencies with their numbers.
func expandUnits(text string) string {
	text = reCurrencyBefore().replaceAllFunc(text, func(c *captures) string {
		scale := c.text(3)
		switch c.text(4) {
		case "M", "m":
			scale = "triệu"
		case "B", "b":
			scale = "tỷ"
		case "K", "k":
			scale = "nghìn"
		}
		return readPrice(c.text(2), scale, currencySymbols[c.text(1)])
	})
	text = reCurrencyAfter().replaceAllFunc(text, func(c *captures) string {
		return readPrice(c.text(1), c.text(2), currencySymbols[c.text(3)])
	})
	text = rePercent().replaceAllFunc(text, func(c *captures) string {
		return readMeasure(c.text(1)) + " phần trăm"
	})
	text = reUnit().replaceAllFunc(text, func(c *captures) string {
		number, unit := c.text(1), c.text(3)
		switch {
		case len(unit) > 1 || isASCIILower(rune(unit[0])) || unit == "W":
		case strings.Contains("GMBK", unit):
			return c.text(0)
		case !strings.ContainsAny(number, ".,") && !(unit == "L" && containerWords.has(wordBefore(c.before()))):
			return c.text(0)
		}
		if utf8.RuneCountInString(unit) == 1 {
			// "2 b c" is left of the formula "2bc". "5 m x 20 m" is no formula.
			next, _ := firstWord(c.after())
			if next = trimWord(next); len(next) == 1 && isASCIILetter(rune(next[0])) && next != "x" {
				return c.text(0)
			}
		}
		return readPrice(number, c.text(2), unitName(unit))
	})
	return reLoneUnit().replaceAllFunc(text, func(c *captures) string {
		return " " + unitName(c.text(1)) + " "
	})
}

// expandCompoundUnits reads "50 km/h".
func expandCompoundUnits(text string) string {
	name := func(unit string) string {
		if unit == "M" {
			return "triệu"
		}
		return unitName(unit)
	}
	return reCompoundUnit().replaceAllFunc(text, func(c *captures) string {
		number, hasNumber := c.group(1)
		over, under := c.text(2), c.text(3)
		if hasNumber {
			return readMeasure(number) + " " + name(over) + " trên " + name(under) + " "
		}
		_, isUnit1 := unitNames()[toLower(over)]
		_, isUnit2 := unitNames()[toLower(under)]
		switch {
		case isUnit1 && isUnit2:
			return " " + name(over) + " trên " + name(under) + " "
		case len(over) == 1 && len(under) == 1:
			return " " + letterOr(over) + " trên " + letterOr(under) + " " // "P/E"
		}
		return c.text(0) // "ML/AI" is for the acronyms
	})
}

// letterOr returns the name of a letter, or s itself if it is none.
func letterOr(s string) string {
	if name, ok := letterNames[toLower(s)]; ok {
		return name
	}
	return s
}

// fixEnglishThousands writes "1,234,567.89" as "1234567,89".
func fixEnglishThousands(text string) string {
	return reEnglishThousands().replaceAllFunc(text, func(c *captures) string {
		number := c.text(0)
		if !strings.Contains(number, ".") && strings.Count(number, ",") == 1 {
			return number // "1,234" is a decimal in Vietnamese
		}
		return strings.ReplaceAll(strings.ReplaceAll(number, ",", ""), ".", ",")
	})
}

// expandPowersOfTen reads "5 x 10^3".
func expandPowersOfTen(text string) string {
	return rePowerOfTen().replaceAllFunc(text, func(c *captures) string {
		return " " + readMeasure(c.text(1)) + " nhân mười mũ " + readExponent(c.text(2)) + " "
	})
}

// expandScientific reads "1e5".
func expandScientific(text string) string {
	return reScientific().replaceAllFunc(text, func(c *captures) string {
		sign := " "
		if c.text(1) != "" {
			sign = " âm "
		}
		return sign + readScientific(c.text(2)) + " "
	})
}
