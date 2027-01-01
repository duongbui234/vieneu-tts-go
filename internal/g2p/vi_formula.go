package g2p

import (
	"strings"
	"sync"
)

// This file follows the part of src/lang/vi/mod.rs that finds formulas in ordinary
// text, without tags: "E = mc²", "b² - 4ac".

var (
	mathFunctionWords = setOf(`
		sin cos tan cot sec csc sinh cosh tanh coth arcsin arccos arctan asin acos atan log ln lg
		exp lim max min sup inf det dim deg gcd lcm mod arg sgn rank tr
	`)
	differentials = setOf(`dx dy dz du dv dt`)

	// What makes a formula of a line of numbers and letters.
	strongMath = sync.OnceValue(func() *runeSet { return runesOf("=√∫±≤≥≠" + scripts()) })
	// What a formula can have besides ASCII letters and digits, and which of that is no
	// mere punctuation.
	mathEvidence = sync.OnceValue(func() *runeSet {
		return runesOf("+-–—*/=±≤≥≠≈×÷√∫^'!½¼¾⅓⅔∆∑" + greek + scripts())
	})
	mathCharacters = sync.OnceValue(func() *runeSet {
		return runesOf("()[]{}+-–—*/=±≤≥≠≈×÷√∫|!'^.,;:°½¼¾⅓⅔∆∑" + greek + scripts())
	})
)

const greek = "αβγδεζηθικλμνξοπρςστυφχψω" + "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡ\u03a2ΣΤΥΦΧΨΩ"

// scripts are all superscripts and subscripts.
func scripts() string {
	var b strings.Builder
	for _, table := range []map[rune]string{superscripts, subscripts} {
		for r := range table {
			b.WriteRune(r)
		}
	}
	return b.String()
}

// isMathToken reports whether token can be part of a formula. If needsOperator is set,
// it looks like a word ("ma", "khi") and counts only next to an operator: "F = ma".
func isMathToken(token string) (ok, needsOperator bool) {
	hasEvidence := false
	for _, r := range token {
		if isASCIILetter(r) {
			continue
		}
		if !isDigit(r) && !mathCharacters().contains(r) {
			return false, false
		}
		hasEvidence = hasEvidence || isDigit(r) || mathEvidence().contains(r)
	}
	words := strings.FieldsFunc(token, func(r rune) bool { return !isASCIILetter(r) })
	for _, w := range words {
		if len(w) > 3 && !mathFunctionWords.has(toLower(w)) {
			return false, false
		}
	}
	if len(words) != 1 || len(words[0]) == 1 || hasEvidence {
		return true, false
	}
	word := toLower(words[0])
	return true, !mathFunctionWords.has(word) && !differentials.has(word)
}

// hasOperator leaves out "/" and the root, which next to a word without accents do
// not prove that it is a variable.
func hasOperator(token string) bool { return strings.ContainsAny(token, "=+-–—±*×÷") }

// splitVariables puts spaces between the letters of word, unless it is a function or,
// if keepUnits is set, a unit.
func splitVariables(word string, keepUnits bool) string {
	lower := toLower(word)
	if _, isUnit := measureUnits[lower]; isUnit && keepUnits || mathFunctionWords.has(lower) {
		return word
	}
	return spaceOut(word)
}

// readFormulaSigns reads the "!" and "-" of a formula.
func readFormulaSigns(formula string) string {
	formula = reFactorial().replaceAll(formula, " giai thừa ")
	return reBinaryMinus().replaceAll(formula, " trừ ")
}

// expandFormulas finds runs of tokens that can only be formulas and reads what the
// later stages would take for something else: products of variables, factorials and
// subtractions. Each line gets single spaces on the way.
func expandFormulas(text string) string {
	lines := strings.Split(text, "\n")
	for i, line := range lines {
		tokens := strings.Fields(line)
		if len(tokens) < 2 {
			continue
		}
		if strings.ContainsFunc(line, strongMath().contains) {
			tokens = expandFormulasOf(tokens)
		}
		lines[i] = strings.Join(tokens, " ")
	}
	return strings.Join(lines, "\n")
}

// expandFormulasOf is expandFormulas for the tokens of a line.
func expandFormulasOf(tokens []string) []string {
	type class struct{ ok, needsOperator bool }
	classes := make([]class, len(tokens))
	for i, t := range tokens {
		classes[i].ok, classes[i].needsOperator = isMathToken(t)
	}
	isOperator := func(i int) bool {
		return i >= 0 && i < len(tokens) && classes[i].ok && hasOperator(tokens[i])
	}
	isMath := func(i int) bool {
		return classes[i].ok && (!classes[i].needsOperator || isOperator(i-1) || isOperator(i+1))
	}
	var out []string
	for from := 0; from < len(tokens); {
		to := from
		for to < len(tokens) && isMath(to) {
			to++
		}
		if to == from {
			out = append(out, tokens[from])
			from++
			continue
		}
		run := strings.Join(tokens[from:to], " ")
		if to == from+1 {
			// "id=1;" alone is no formula.
			run = strings.ReplaceAll(run, "=", "")
		}
		if !strings.ContainsFunc(run, strongMath().contains) {
			out = append(out, tokens[from:to]...)
			from = to
			continue
		}
		var parts []string
		for i := from; i < to; i++ {
			// In "170 km²" and "km²" it is a unit, and in "= mg" a product.
			keepUnits := i == from || strings.ContainsFunc(tokens[i-1], isDigit)
			parts = append(parts, reMathWord().replaceAllFunc(tokens[i], func(c *captures) string {
				return splitVariables(c.text(0), keepUnits)
			}))
		}
		out = append(out, readFormulaSigns(strings.Join(parts, " ")))
		from = to
	}
	return out
}

var (
	// "5! = 120" and "O(n!)", but not "tuyệt!".
	rePlainFactorial = lazy(`(?<=\b[0-9a-zA-Z])!(?=\s*[)=/,(+\u00d7*-])`)
	reMinusFunction  = lazy(`(?<=\s)[-\u2013\u2014](?=(?:sin|cos|tan|cot|log|ln|lim)\b)`)
	// "x - a".
	reMinusVariables = lazy(`\b([a-z])\s+[-–—]\s+([a-z])\b`)
)

func expandPlainMath(text string) string {
	text = expandFormulas(text)
	text = rePlainFactorial().replaceAll(text, " giai thừa ")
	text = reMinusFunction().replaceAll(text, " âm ")
	return reMinusVariables().replaceAll(text, "$1 trừ $2")
}
