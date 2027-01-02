package g2p

import (
	"maps"
	"slices"
	"strconv"
	"strings"
	"unicode"

	_ "embed"
)

// This file follows src/lang/vi/mod.rs, where the stages of the normalizer are and
// their order. The order matters: each stage counts on what the ones before it have
// taken. So "T2" is a weekday before any stage sees a letter and a digit, "3-1" is a
// score before it can be a date, and so on down to the single letters.

// A sentence is what the stages need to know besides the text that they change.
type sentence struct {
	dict *Dict // nil if there is none
	// vietnamese is set if a letter has an accent, in any language. Paths and
	// addresses are then read in Vietnamese.
	vietnamese bool
	// english is set if the text seems to be English and nothing else. Its numbers
	// and symbols are then read in English.
	english bool
}

var (
	reExtraSpaces  = lazy(`[ \t\xA0]+`)
	reMathTag      = lazy(`(?si)<math>(.*?)</math>`)
	reMathWord     = lazy(`[a-zA-Z]+`)
	reLeadingMinus = lazy(`^[-–—]\s*([a-zA-Z0-9])`)
	reEnglishTag   = lazy(`(?si)<en>.*?</en>`)
	// With a space on both sides U+2212 is a subtraction. Otherwise it is a sign.
	reMinusSign  = lazy(`(?<!\s)\u{2212}|\u{2212}(?!\s)`)
	reNaturalLog = lazy(`\bln\b`)
	// These two are for formulas: "n!", "(n+1)!", and "a-b" but not "(-b".
	reFactorial   = lazy(`(?<=[0-9A-Za-z)])!`)
	reBinaryMinus = lazy(`(?<=[0-9A-Za-z)])\s*[-–—]\s*(?=[0-9A-Za-z(∫√])`)
)

// normalize writes text in the words that a Vietnamese speaker would say, in lower
// case. Parts to be read in English are in <en>..</en>. It is normalize(text,
// punc_norm) of sea-g2p. With a nil dictionary fewer words are recognized in
// addresses and in capitals.
func normalize(text string, dict *Dict, puncNorm bool) string {
	text = nfc(foldCharacters(strings.ToValidUTF8(text, "\ufffd")))
	text = foldLetters(stripMarkdown(text))
	text = ellipses.Replace(text)
	if strings.Contains(text, "−") {
		text = reMinusSign().replaceAll(text, "-")
	}
	// G2P would spell "ln". People say "log".
	text = reNaturalLog().replaceAll(text, "log")

	// In <math> all letters are variables. What is in there is never English.
	hasMath := strings.Contains(text, "<") && strings.Contains(toLower(text), "<math>")
	if hasMath {
		text = reMathTag().replaceAllFunc(text, func(c *captures) string {
			formula := reMathWord().replaceAllFunc(c.text(1), func(c *captures) string {
				return splitVariables(c.text(0), false)
			})
			formula = strings.TrimLeftFunc(readFormulaSigns(formula), unicode.IsSpace)
			return " " + reLeadingMinus().replaceFirst(formula, "âm $1") + " "
		})
	}

	// What the author has marked as English stays as it is.
	var english []string
	text = reEnglishTag().replaceAllFunc(text, func(c *captures) string {
		english = append(english, c.text(0))
		return "ENTOKEN" + strconv.Itoa(len(english)-1)
	})
	s := detectLanguage(text)
	s.dict = dict
	s.english = s.english && !hasMath
	text = strings.TrimSpace(reExtraSpaces().replaceAll(s.clean(text), " "))
	if len(english) > 0 {
		// As upstream: with more than ten tags, "entoken1" also takes the start of
		// "entoken10". In one go for the same reasons as masks.restore.
		parts := strings.Split(text, "entoken")
		for i, part := range parts[1:] {
			if r, _ := nextRune(part, 0); isDigit(r) && int(r-'0') < len(english) {
				parts[i+1] = english[r-'0'] + part[1:]
			} else {
				parts[i+1] = "entoken" + part
			}
		}
		text = strings.Join(parts, "")
	}
	text = strings.TrimSpace(reExtraSpaces().replaceAll(text, " "))
	if puncNorm {
		return PuncNorm(text)
	}
	return text
}

var ellipses = strings.NewReplacer("\u2024", ".", "\u2025", ".", "\u2026", ".")

// foldCharacters replaces invisible and look-alike characters, which texts from Word,
// the web or a PDF are full of, with the plain ones that the patterns know. The model
// would make noise of them.
func foldCharacters(text string) string {
	if all(text, func(r rune) bool { return ' ' <= r && r < 0x7f || r == '\n' || r == '\t' }) {
		return text
	}
	var b strings.Builder
	b.Grow(len(text))
	for _, r := range text {
		switch r {
		case '\n', '\r', '\t':
			b.WriteRune(r)
		case '\u2018', '\u2019':
			b.WriteByte('\'')
		case '\u2010', '\u2011': // hyphens
			b.WriteByte('-')
		case '\u27e8':
			b.WriteByte('(')
		case '\u27e9':
			b.WriteByte(')')
		case '\u2103':
			b.WriteString("°C")
		case '\u2109':
			b.WriteString("°F")
		case '\u200b', '\u200c', '\u00ad': // these keep syllables apart
			b.WriteByte(' ')
		case '\u200d', '\u2060', '\ufeff', '\u034f', '\u180e': // and these join them
		default:
			if unicode.IsSpace(r) {
				b.WriteByte(' ')
			} else if !unicode.IsControl(r) {
				b.WriteRune(r)
			}
		}
	}
	return b.String()
}

var reLatinWord = lazy(`\b[a-zA-Z]{2,}\b`)

// detectLanguage takes a text without accents for English if it has three words with
// small letters, or two that are common English words and not both Vietnamese syllables.
func detectLanguage(text string) sentence {
	s := sentence{vietnamese: strings.ContainsFunc(text, func(r rune) bool { return isNotASCII(r) && isAlphabetic(r) })}
	if s.vietnamese {
		return s
	}
	words, common, foreign := 0, 0, false
	reLatinWord().each(text, func(c *captures) bool {
		if word := c.text(0); strings.ContainsFunc(word, isASCIILower) {
			words++
			if englishWords().has(word) {
				common++
				foreign = foreign || !isPlainSyllable(word)
			}
		}
		s.english = words >= 3 || common >= 2 && foreign
		return !s.english
	})
	return s
}

// A mask is a word of letters that stands for a span that no later stage may touch.
type mask struct{ name, text string }

type masks []mask

// hide returns the mask for text.
func (m *masks) hide(text string) string {
	digits := strconv.Itoa(len(*m))
	digits = strings.Repeat("0", max(0, 4-len(digits))) + digits
	name := "mask" + strings.Map(func(r rune) rune { return r - '0' + 'a' }, digits) + "mask"
	*m = append(*m, mask{name, text})
	return name
}

// restore puts the spans back, in one go, as the time would grow with the square of the
// text. Names of masks that the author has written in a span stay there. Upstream
// replaces those too, so that a text of 1,000 characters, where each of 30 spans names
// the next one twice, would become one of some gigabytes.
func (m masks) restore(text string) string {
	if len(m) == 0 {
		return text
	}
	spans := make(map[string]string, len(m))
	for _, mask := range m {
		spans[mask.name] = mask.text
	}
	parts := strings.Split(text, "mask")
	var b strings.Builder
	b.WriteString(parts[0])
	for i := 1; i < len(parts); i++ {
		if span, ok := spans["mask"+parts[i]+"mask"]; ok && i+1 < len(parts) {
			i++
			b.WriteString(span + parts[i])
		} else {
			b.WriteString("mask" + parts[i])
		}
	}
	return b.String()
}

var (
	reEnglishToken = lazy(`(?i)ENTOKEN\d+`)
	reInnerEnglish = lazy(`(?i)(?s)(__start_en__.*?__end_en__|<en>.*?</en>)`)
	reDigitDot     = lazy(`(\d+)\.(\d+)`)
)

// clean is the staged part of the normalizer.
func (s sentence) clean(text string) string {
	var hidden masks
	text = s.protect(text, &hidden)
	text = s.hideBrands(text, &hidden)

	text = expandForeignPhones(text)
	text = expandWeekdays(text)
	if !s.english {
		text = expandUnitRanges(text)
	}
	text = expandSandwichDigits(text)
	if s.english {
		text = expandEnglish(text)
	}
	text = expandSuperscripts(text)
	if !s.english {
		text = expandPlainMath(text)
	}
	text = splitCamelCase(text)
	// Again, because "ViettelPay" is now "Viettel Pay".
	text = s.hideBrands(text, &hidden)
	if !s.english {
		text = expandCodes(text)
		text = reFormulaFactor().replaceAll(text, "$1 ")
	}
	text = expandArithmetic(text)
	text = expandAbbreviations(text)
	text = expandAddressesAndMoney(text)
	text = expandPercentsAndScores(text)
	text = expandDates(text)
	text = expandTimes(text)
	text = expandPhones(text)
	text = expandRangesAndSigns(text)

	text = expandScientific(text)
	text = expandHeightAndWeight(text)
	text = expandSizes(text, s.english)
	text = expandCompoundUnits(text)
	text = expandUnits(text)
	text = expandLongNumbers(text)
	text = fixEnglishThousands(text)
	text = expandDecimals(text)
	text = s.expandOthers(text)
	text = expandNumbers(text)
	text = dropDoubleMinus(text)

	text = reInnerEnglish().replaceAllFunc(text, func(c *captures) string { return hidden.hide(c.text(0)) })
	if !s.english {
		text = expandLoneLetters(text) // G2P reads the "B" of "plan B"
	}
	text = reDigitDot().replaceAll(text, "$1 chấm $2")

	text = hidden.restore(text)
	text = strings.ReplaceAll(text, enStart, "<en>")
	text = strings.ReplaceAll(text, enEnd, "</en>")
	text = strings.NewReplacer("_", " ", "-", " ").Replace(text)
	return toLower(cleanPunctuation(text))
}

var (
	// Exceptions in camelCase or with "&" that other stages would break: "arXiv",
	// "GD&ĐT".
	reEarlyReplaced = onFirstUse(func() *regex {
		words := slices.DeleteFunc(replaced(), func(word string) bool {
			for i := 1; i < len(word); i++ {
				if isASCIILower(rune(word[i-1])) && 'A' <= word[i] && word[i] <= 'Z' {
					return false
				}
			}
			return !strings.Contains(word, "&")
		})
		return mustCompile(`\b(?:` + anyOf(words) + `)\b`)
	})

	//go:embed data/vi_brands.tsv
	brandList string
	// brands are the readings of brands by their names in lower case.
	brands = onFirstUse(func() map[string]string {
		names := map[string]string{}
		for line := range strings.Lines(brandList) {
			name, reading, ok := strings.Cut(strings.TrimSpace(line), "\t")
			if ok && name[0] != '#' {
				names[toLower(strings.Join(strings.Fields(name), " "))] = strings.TrimSpace(reading)
			}
		}
		return names
	})
	reBrand = onFirstUse(func() *regex {
		names := longestFirst(slices.Collect(maps.Keys(brands())))
		return mustCompile(`(?i)\b(?:` + strings.ReplaceAll(anyOf(names), " ", `\s+`) + `)\b`)
	})
)

// protect reads addresses, paths and some exceptions, and hides them from the
// later stages.
//
// As upstream, a mail address inside another address is lost. It is hidden first, then
// the name of its mask is read as a part of the address around it, so that
// "https://vidu.vn/dat-lai?email=vidu@vidu.vn" ends in "email equals maskaaaamask".
func (s sentence) protect(text string, hidden *masks) string {
	text = reEnglishToken().replaceAllFunc(text, func(c *captures) string { return hidden.hide(toLower(c.text(0))) })
	text = reMail().replaceAllFunc(text, func(c *captures) string { return hidden.hide(s.readMails(c.text(0))) })
	text = reTechnical().replaceAllFunc(text, func(c *captures) string {
		span := c.text(0)
		isPhrase := all(span, func(r rune) bool { return r == '-' || isASCIILetter(r) })
		if isPhrase && strings.Contains(span, "-") && strings.ContainsFunc(span, isASCIILower) {
			return strings.ReplaceAll(span, "-", " ") // "text-to-speech"
		}
		if !s.english && reReplaced().match(span) {
			return hidden.hide(replacement(span))
		}
		return hidden.hide(s.readTechnical(span))
	})
	return reEarlyReplaced().replaceAllFunc(text, func(c *captures) string { return hidden.hide(replacement(c.text(0))) })
}

func (s sentence) hideBrands(text string, hidden *masks) string {
	if s.english {
		return text
	}
	return reBrand().replaceAllFunc(text, func(c *captures) string {
		name := toLower(strings.Join(strings.Fields(c.text(0)), " "))
		return hidden.hide(brands()[name])
	})
}

// A range with the unit on both sides: "20°C-25°C", "8h30-17h", "$5-$10". The later
// stages only know a dash between digits.
var (
	reRangeSameUnit = lazy(`(?<![\p{L}\d.,/_–—-])(-?\d+(?:[.,]\d+)*(°[CF]?|%|km/h|m/s|km[2²]|m[23²³]|kWh|km|cm|mm|kg|mg|ml|tr|GB|MB|TB|m|g|l|L|k))[-–—](?=-?\d+(?:[.,]\d+)*\2(?![\p{L}\d²³]))`)
	reRangeClock    = lazy(`(?<![\p{L}\d.,/_–—-])(\d{1,2}h(?:\d{2})?)[-–—](?=\d{1,2}h(?:\d{2})?(?![\p{L}\d]))`)
	reRangeCurrency = lazy(`(([$€¥£₩₫])\d+(?:[.,]\d+)*[KMB]?)[-–—](?=\2\d)`)
)

func expandUnitRanges(text string) string {
	if strings.Contains(text, "=") || !strings.ContainsAny(text, "-–—") {
		return text // next to "=" the dash is a minus
	}
	text = reRangeSameUnit().replaceAll(text, "$1 đến ")
	text = reRangeClock().replaceAll(text, "$1 đến ")
	return reRangeCurrency().replaceAll(text, "$1 đến ")
}

// "10⁻³" and "10²³" are one exponent each. Symbols are read one by one, which would
// make squares and cubes of them. Only units have "mét vuông": "r²" is "r bình
// phương".
var (
	reSquareUnit        = lazy(`\b(km|cm|mm|m)\u00b2`)
	reCubicUnit         = lazy(`\b(km|cm|mm|m)\u00b3`)
	reSignedSuperscript = lazy(`([\u207b\u207a])([\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079]+)`)
	reSuperscripts      = lazy(`[\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079]{2,}`)

	superscriptDigits = strings.NewReplacer("⁰", "0", "¹", "1", "²", "2", "³", "3", "⁴", "4",
		"⁵", "5", "⁶", "6", "⁷", "7", "⁸", "8", "⁹", "9")
)

func expandSuperscripts(text string) string {
	if isASCII(text) {
		return text
	}
	text = reSquareUnit().replaceAll(text, "${1}2")
	text = reCubicUnit().replaceAll(text, "${1}3")
	text = reSignedSuperscript().replaceAllFunc(text, func(c *captures) string {
		sign := ""
		if c.text(1) == "⁻" {
			sign = "trừ "
		}
		return " mũ " + sign + readNumber(superscriptDigits.Replace(c.text(2))) + " "
	})
	return reSuperscripts().replaceAllFunc(text, func(c *captures) string {
		return " mũ " + readNumber(superscriptDigits.Replace(c.text(0))) + " "
	})
}

var (
	reCamelWord = lazy(`\b[a-zA-Z]{3,}\b`)
	reCamelCase = lazy(`(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])`)
	// The "6" of "6CO2" leaves the formula, but not the "3" of "3D" or "14H30".
	reFormulaFactor = lazy(`\b(\d)(?!H\d{2}\b)(?=[A-Z][a-z]|[A-Z][A-Z]?\d|[A-Z][A-Z][a-z])`)
)

// splitCamelCase puts spaces in "ChatBot", but not in "NaCl" and "kWh".
func splitCamelCase(text string) string {
	return reCamelWord().replaceAllFunc(text, func(c *captures) string {
		word := c.text(0)
		lower := toLower(word)
		if _, isUnit := measureUnits[lower]; isUnit || lower == word || isChemical(word) {
			return word
		}
		// Without a small letter there is nothing to split.
		return reCamelCase().replaceAll(word, " ")
	})
}

// isChemical reports whether word, in letters, is a chemical formula of two or more
// elements. None has the same element of two letters twice in a row, which leaves
// "MoMo" and "LaLa" out.
func isChemical(word string) bool {
	last, n := "", 0
	for word != "" {
		size := 1
		if len(word) > 1 && isASCIILower(rune(word[1])) {
			size = 2
		}
		element := word[:size]
		if !chemicalElements.has(element) || size == 2 && element == last {
			return false
		}
		last, word = element, word[size:]
		n++
	}
	return n > 1
}

var (
	// Next to these words, a dash is a minus or a range.
	reMinusAfterWord  = lazy(`(?i)\b(b\u1eb1ng|t\u00ednh|k\u1ebft qu\u1ea3)\s+(\d+(?:[.,]\d+)?)\s*[-\u2013\u2014]\s*(\d+(?:[.,]\d+)?)\b`)
	reMinusBeforeWord = lazy(`(?i)\b(\d+(?:[.,]\d+)?)\s*[-\u2013\u2014]\s*(\d+(?:[.,]\d+)?)\s+(b\u1eb1ng|t\u00ednh|k\u1ebft qu\u1ea3)\b`)
	reRangeAfterWord  = lazy(`(?i)\b(t\u1eeb|kho\u1ea3ng|trong)\s+(\d+(?:[.,]\d+)?)\s*[-\u2013\u2014]\s*(\d+(?:[.,]\d+)?)\b`)
	reMinusEquals     = lazy(`([\d./]+)\s*[-\u2013\u2014]\s*([\d./]+)\s*=`)
	reEqualsMinus     = lazy(`=\s*[-\u2013\u2014](\d+(?:[./]\d+)?)`)
)

func expandArithmetic(text string) string {
	text = expandPowersOfTen(text)
	text = reMultiply().replaceAllFunc(text, func(c *captures) string { return expandMultiply(c.text(0)) })
	if !strings.ContainsAny(text, "-–—") {
		return text
	}
	text = reMinusAfterWord().replaceAll(text, " $1 $2 trừ $3 ")
	text = reMinusBeforeWord().replaceAll(text, " $1 trừ $2 $3 ")
	text = reRangeAfterWord().replaceAll(text, " $1 $2 đến $3 ")
	text = reMinusEquals().replaceAll(text, "$1 trừ $2 =")
	return reEqualsMinus().replaceAll(text, "= âm $1")
}

var (
	// "P.5", "Q. 1" and "Đ.3/2", but not "P.S.".
	reAddressDot = lazy(`\b([PQĐ])\.\s*(?=\d)`)
	// "15tr" and "1tr5". "100k" is left as it is: people also say "một trăm ca".
	reMillions = lazy(`\b(\d{1,4})tr(\d)?(?![\w])`)
)

func expandAddressesAndMoney(text string) string {
	text = reAddressDot().replaceAllFunc(text, func(c *captures) string {
		return map[string]string{"P": " phường ", "Q": " quận ", "Đ": " đường "}[c.text(1)]
	})
	text = reMillions().replaceAllFunc(text, func(c *captures) string {
		out := " " + readNumber(c.text(1)) + " triệu "
		if digit, ok := c.group(2); ok {
			out += readNumber(digit) + " trăm nghìn "
		}
		return out
	})
	return expandScientific(text)
}

var (
	rePercentRange = lazy(`(\d+(?:[.,]\d+)?)\s*[-–—]\s*(\d+(?:[.,]\d+)?)\s*%`)
	reMinusPercent = lazy(`(?<![\d.,])[-–—]\s?(\d+(?:[.,]\d+)?)\s*%`)
	// "thắng 2-1", "Việt Nam 3-0 Lào".
	reScoreAfterWord = lazy(`(?i)\b(thắng|thua|hòa|hoà|tỉ số|tỷ số|chung cuộc|đánh bại|cầm hòa|cầm hoà)\s+(\d{1,2})\s*[-–—]\s*(\d{1,2})\b`)
	reScoreOfTeams   = lazy(`(\p{Lu}\p{L}+(?:\s\p{Lu}\p{L}+)?)\s(\d{1,2})\s*[-–—]\s*(\d{1,2})\s(\p{Lu}\p{L}+)`)
)

// notTeams are words that make a range of the numbers after them: "Điều 3-5 Luật".
var notTeams = setOf(`
	điều khoản chương mục phần điểm tiết tập quyển hồi kỳ kì quý tháng ngày năm tuần từ khoảng trong
	bài câu trang dòng khóa khoá
`)

func expandPercentsAndScores(text string) string {
	if !strings.ContainsAny(text, "-–—") {
		return text
	}
	text = rePercentRange().replaceAll(text, "$1 đến $2%")
	text = reMinusPercent().replaceAll(text, " âm $1% ")
	text = reScoreAfterWord().replaceAllFunc(text, func(c *captures) string {
		return c.text(1) + " " + readNumber(c.text(2)) + " " + readNumber(c.text(3))
	})
	return reScoreOfTeams().replaceAllFunc(text, func(c *captures) string {
		team := c.text(1)
		if notTeams.has(toLower(team[strings.LastIndexByte(team, ' ')+1:])) {
			return c.text(0)
		}
		return team + " " + readNumber(c.text(2)) + " " + readNumber(c.text(3)) + " " + c.text(4)
	})
}

var (
	// The "+84" proves that it is a telephone number, so any separator will do.
	reForeignPhone = lazy(`(?<![\d.,(])\+84[\s.\-–—]\d{1,3}[\s.\-–—]\d{3,4}[\s.\-–—]\d{3,4}(?![.,\-–—]?\d)`)
	reDashGroups   = lazy(`\b\d+(?:[\u2013\-\u2014]\d+){2,}\b`)
	// "(028) 0012 3456", but not "1.000 000 000".
	reLandline   = lazy(`(?<![\d.,])\(?(?:\+84\s?|0)\d{1,3}\)?\s\d{3,4}\s\d{3,4}(?!\d)`)
	rePhoneSpace = lazy(`\b0\d{2,3}(?:\s\d{3}){2}\b`)
	reHotline    = lazy(`\b(1800|1900)[\s.\-–—]?(\d{3,6})\b`)
)

// readDigitGroups reads the groups of digits in text, with a pause after each.
func readDigitGroups(text string) string {
	groups := strings.FieldsFunc(text, notDigit)
	for i, g := range groups {
		groups[i] = readDigits(g)
	}
	return strings.Join(groups, ", ")
}

// expandForeignPhones comes early: other stages would find a date or a fraction in
// the number.
func expandForeignPhones(text string) string {
	if !strings.Contains(text, "+84") {
		return text
	}
	return reForeignPhone().replaceAllFunc(text, func(c *captures) string {
		return " cộng " + readDigitGroups(c.text(0)) + " "
	})
}

func expandPhones(text string) string {
	text = reDashGroups().replaceAllFunc(text, func(c *captures) string {
		groups := strings.FieldsFunc(c.text(0), func(r rune) bool { return r == '-' || r == '–' || r == '—' })
		for i, g := range groups {
			groups[i] = readDigits(g)
		}
		return strings.Join(groups, ", ")
	})
	text = reLandline().replaceAllFunc(text, func(c *captures) string {
		plus := " "
		if strings.Contains(c.text(0), "+") {
			plus = " cộng "
		}
		return plus + readDigitGroups(c.text(0)) + " "
	})
	text = rePhoneSpace().replaceAllFunc(text, func(c *captures) string {
		groups := strings.Fields(c.text(0))
		for i, g := range groups {
			groups[i] = readDigits(g)
		}
		return strings.Join(groups, ", ")
	})
	return reHotline().replaceAllFunc(text, func(c *captures) string {
		return " " + readDigits(c.text(1)) + " " + readDigits(c.text(2)) + " "
	})
}

var (
	reTenToThe    = lazy(`\b10\^([-+]?\d+)\b`)
	reSpacedMinus = lazy(`(?<=\S)\s+\u{2212}\s+(?=\S)`)
	// A minus in front of a number, which the units and decimals would lose. In "5 -10
	// kg" it may be a range and is left.
	reMinusDecimal  = lazy(`(?<![\w.,/–—-])-(?=[0-9]+(?:\.[0-9]{3})*,[0-9]+(?![0-9]|[.,][0-9]))`)
	reMinusNumber   = lazy(`(?<![\w.,/^–—-])(?<!\d\s)-(?=[0-9]+(?:\.[0-9]+)*(?![0-9]|[.,/-][0-9]))`)
	reMinusCurrency = lazy(`(?<![\w.,/^–—-])(?<!\d\s)-(?=[$€¥£₩₫]\s?[0-9])`)
	reRange         = lazy(`(?<!\d)(?<!\d[,.])(?<![a-zA-Z])(\d{1,15}(?:[,.]\d{1,15})?)(\s*)[\u2013\-\u2014](\s*)(\d{1,15}(?:[,.]\d{1,15})?)(?!\d)(?![.,]\d)(?![a-zA-Z])`)
	// A minus in front of a variable or function, after an operator or a bracket. So "a
	// - b" stays a subtraction.
	reMinusVariable       = lazy(`(?<=[(\[{=\u00b1+*/\u00d7\u00f7])[-\u2013\u2014]((?:sin|cos|tan|cot|log|ln|lim)\b|[a-zA-Z]\b)`)
	reMinusSpacedVariable = lazy(`(?<=[(\[{=\u00b1+*/\u00d7\u00f7]\s)[-\u2013\u2014]((?:sin|cos|tan|cot|log|ln|lim)\b|[a-zA-Z]\b)`)
	// Subtractions in a formula: "b² - 4ac", "5 - 2x", "2x - 5".
	reMinusAfterPower    = lazy(`(?<=[\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u207f\u2071])\s*[-\u2013\u2014]\s*`)
	reMinusBeforeProduct = lazy(`\s[-\u2013\u2014]\s(?=\d+[a-zA-Z])`)
	reMinusAfterProduct  = lazy(`(?<=\d[a-zA-Z])\s[-\u2013\u2014]\s(?=\d)`)
	reLoneDash           = lazy(`(?<=\s)[\u2013\-\u2014](?=\s)`)
	reArrow              = lazy(`\s*(?:->|=>)\s*`)
)

// expandRangesAndSigns reads what is left of dashes. Dates, scores and telephone
// numbers have taken theirs, so one between two numbers is a range.
func expandRangesAndSigns(text string) string {
	text = reTenToThe().replaceAllFunc(text, func(c *captures) string { return "mười mũ " + readExponent(c.text(1)) })
	text = reSpacedMinus().replaceAll(text, " trừ ")
	if !strings.ContainsAny(text, "-–—=") {
		return text
	}
	text = reMinusDecimal().replaceAll(text, " âm ")
	text = reMinusNumber().replaceAll(text, " âm ")
	text = reMinusCurrency().replaceAll(text, " âm ")
	text = reRange().replaceAllFunc(text, func(c *captures) string {
		from, to := c.text(1), c.text(4)
		if c.text(2) != "" && c.text(3) == "" {
			return c.text(0) // in "5 -3" the minus is a sign
		}
		size := func(s string) int { return len(s) - strings.Count(s, ".") - strings.Count(s, ",") }
		if d := size(from) - size(to); -1 <= d && d <= 1 {
			return " " + from + " đến " + to + " "
		}
		return " " + from + " " + to + " "
	})
	text = reMinusVariable().replaceAll(text, " âm $1 ")
	text = reMinusSpacedVariable().replaceAll(text, " âm $1 ")
	text = reMinusAfterPower().replaceAll(text, " trừ ")
	text = reMinusBeforeProduct().replaceAll(text, " trừ ")
	text = reMinusAfterProduct().replaceAll(text, " trừ ")
	text = reLoneDash().replaceAll(text, ",")
	return reArrow().replaceAll(text, " sang ")
}

var (
	reLongNumber = lazy(`(?<!\d)(?<!\d[,.])([-–—]?)(\d{7,})(?!\d)(?![.,]\d)`)
	reManyCommas = lazy(`\b(\d+(?:,\d+){2,})\b`)
	// The "%" has gone with the units.
	reCommaDecimal = lazy(`(?<![\d.])(\d+(?:\.\d{3})*),(\d+)(%)?`)
	reDotThousands = lazy(`(?<![\d.])\d+(?:\.\d{3})+(?![\d.])`)
	reDoubleMinus  = lazy(`(?i)\bâm\s+âm\s+(\S+)`)
)

// expandLongNumbers reads the numbers of accounts and the like figure by figure.
func expandLongNumbers(text string) string {
	return reLongNumber().replaceAllFunc(text, func(c *captures) string {
		sign := " "
		if c.text(1) != "" {
			sign = " âm "
		}
		return sign + readDigits(c.text(2)) + " "
	})
}

func expandDecimals(text string) string {
	text = reManyCommas().replaceAllFunc(text, func(c *captures) string {
		parts := strings.Split(c.text(1), ",")
		for i, p := range parts {
			parts[i] = readDecimals(p)
		}
		return strings.Join(parts, " phẩy ")
	})
	text = reCommaDecimal().replaceAllFunc(text, func(c *captures) string {
		return " " + readParts(strings.ReplaceAll(c.text(1), ".", ""), " phẩy ", c.text(2)) + " "
	})
	return reDotThousands().replaceAllFunc(text, func(c *captures) string {
		return strings.ReplaceAll(c.text(0), ".", "")
	})
}

// dropDoubleMinus makes one "âm" of two before a number: the author had written
// "nhiệt độ âm -5 độ".
func dropDoubleMinus(text string) string { return keepOneLead(text, reDoubleMinus(), "âm") }

var (
	reDots        = lazy(`\.[\s.]*\.`)
	reBangs       = lazy(`([!?])[!?\s]*[!?]`)
	reExtraCommas = lazy(`,\s*,`)
	reCommaMark   = lazy(`,\s*([.!?;])`)
	reSpaceMark   = lazy(`\s+([,.!?;:])`)
	reMarkLetter  = lazy(`([.,!?;:])([^\s\d<])`)
)

// cleanPunctuation leaves one mark where there are several, no space before it and
// one after it.
func cleanPunctuation(text string) string {
	text = reDots().replaceAll(text, ".")
	text = reBangs().replaceAll(text, "$1")
	text = reExtraSpaces().replaceAll(text, " ")
	text = reExtraCommas().replaceAll(text, ",")
	text = reCommaMark().replaceAll(text, "$1")
	text = reSpaceMark().replaceAll(text, "$1")
	text = collapsePunctRuns(text)
	text = reMarkLetter().replaceAll(text, "$1 $2")
	return strings.Trim(strings.TrimSpace(text), ",")
}
