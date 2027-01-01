package g2p

import (
	"errors"
	"fmt"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"
)

// This file follows src/lang/vi/math.rs: the strict reader of formulas that the
// author has marked. It reads the notation and computes nothing. What it does not
// know is an error, where the normalizer would leave it out without a word.

// mathLetterNames are not those of letterNames.
var mathLetterNames = [26]string{"a", "bê", "xê", "dê", "e", "ép", "giê", "hát", "i", "giây", "ca", "e lờ", "em mờ",
	"nờ", "o", "pê", "quy", "rờ", "ét", "tê", "u", "vê", "vê kép", "ích", "i dài", "giét"}

func mathLetter(token string) (string, bool) {
	if len(token) != 1 || !isASCIILetter(rune(token[0])) {
		return "", false
	}
	return mathLetterNames[token[0]|0x20-'a'], true
}

var mathOperators = map[string]string{
	"=": "bằng", "+": "cộng", "-": "trừ", "*": "nhân", `\times`: "nhân", `\cdot`: "nhân", "/": "chia",
	"<": "nhỏ hơn", ">": "lớn hơn", `\le`: "nhỏ hơn hoặc bằng", `\leq`: "nhỏ hơn hoặc bằng",
	`\ge`: "lớn hơn hoặc bằng", `\geq`: "lớn hơn hoặc bằng", `\ne`: "khác", `\neq`: "khác",
	`\cap`: "giao", `\cup`: "hợp", `\in`: "thuộc", `\notin`: "không thuộc", `\pm`: "cộng trừ",
	`\approx`: "xấp xỉ bằng",
}

// mathSymbols writes symbols as TeX does, so that the parser knows one form.
var mathSymbols = strings.NewReplacer(
	"≥", ` \ge `, "≤", ` \le `, "≠", ` \ne `, "≈", ` \approx `, "×", ` \times `, "·", ` \cdot `,
	"∩", ` \cap `, "∪", ` \cup `, "∈", ` \in `, "∉", ` \notin `, "±", ` \pm `, "−", " - ",
	"∞", ` \infty `, "√", ` \sqrt `, "∛", ` \cbrt `, "α", ` \alpha `, "β", ` \beta `, "γ", ` \gamma `,
	"θ", ` \theta `, "π", ` \pi `, "∑", ` \sum `, "∫", ` \int `, "²", " ^ { 2 } ", "³", " ^ { 3 } ",
)

var mathNames = map[string]string{
	`\alpha`: "an pha", `\beta`: "bê ta", `\gamma`: "gam ma", `\theta`: "thê ta", `\pi`: "pi",
	`\infty`: "vô cùng",
}

var mathFunctions = map[string]string{
	`\sin`: "sin", `\cos`: "cô sin", `\tan`: "tang", `\log`: "lô ga rít", `\ln`: "lô ga rít tự nhiên",
}

// mathSpacing changes how a formula looks, not what it says.
var mathSpacing = []string{`\,`, `\;`, `\!`, `\ `, `\quad`, `\qquad`, `\left`, `\right`}

var (
	reGroupedDecimal  = lazy(`[0-9]+(?:\.[0-9]+)+,[0-9]+`)
	reRadical         = lazy(`([√∛])([A-Za-z]+|[0-9]+(?:[.,][0-9]+)?)`)
	reAmbiguousCommas = lazy(`[0-9],[0-9]+,[0-9]`)
	reMathToken       = lazy(`\\[A-Za-z]+|\\[,;! ]|[0-9]+(?:[.,][0-9]+)?|[^\s]`)
)

const (
	maxMathRunes   = 4096
	maxMathTokens  = 2048
	maxMathNesting = 32
)

// ungroupDecimals writes "1.234,5" as "1234.5". The comma tells its dots from a
// decimal dot.
func ungroupDecimals(text string) (string, error) {
	var err error
	text = reGroupedDecimal().replaceAllFunc(text, func(c *captures) string {
		whole, fraction, _ := strings.Cut(c.text(0), ",")
		for i, group := range strings.Split(whole, ".") {
			if len(group) > 3 || i > 0 && len(group) < 3 {
				err = errors.New("invalid thousands grouping; use 1.234,5 or 1234,5")
			}
		}
		return strings.ReplaceAll(whole, ".", "") + "." + fraction
	})
	return text, err
}

// A mathParser is a recursive descent parser whose methods return what they read,
// in words.
type mathParser struct {
	tokens []string
	pos    int
	depth  int
}

func newMathParser(formula string) (*mathParser, error) {
	if strings.TrimSpace(formula) == "" || utf8.RuneCountInString(formula) > maxMathRunes {
		return nil, fmt.Errorf("math expressions must contain 1–%d characters", maxMathRunes)
	}
	if reAmbiguousCommas().match(formula) {
		return nil, errors.New("use a semicolon between decimal endpoints")
	}
	formula, err := ungroupDecimals(formula)
	if err != nil {
		return nil, err
	}
	formula = reRadical().replaceAllFunc(formula, func(c *captures) string {
		if c.text(1) == "∛" {
			return `\sqrt[3]{` + c.text(2) + "}"
		}
		return `\sqrt{` + c.text(2) + "}"
	})
	tokens := reMathToken().findAll(mathSymbols.Replace(formula))
	tokens = slices.DeleteFunc(tokens, func(t string) bool { return slices.Contains(mathSpacing, t) })
	if len(tokens) > maxMathTokens {
		return nil, fmt.Errorf("math expression exceeds %d tokens", maxMathTokens)
	}
	return &mathParser{tokens: tokens}, nil
}

// at returns the token i places ahead, or "" after the end.
func (p *mathParser) at(i int) string {
	if p.pos+i < len(p.tokens) {
		return p.tokens[p.pos+i]
	}
	return ""
}

func (p *mathParser) peek() string { return p.at(0) }

func (p *mathParser) take() (string, error) {
	token := p.peek()
	if token == "" {
		return "", errors.New("incomplete mathematical expression")
	}
	p.pos++
	return token, nil
}

func (p *mathParser) expect(want string) error {
	token, err := p.take()
	if err == nil && token != want {
		err = errors.New("mismatched mathematical delimiter")
	}
	return err
}

func (p *mathParser) enter() error {
	p.depth++
	if p.depth > maxMathNesting {
		return fmt.Errorf("math nesting exceeds %d levels", maxMathNesting)
	}
	return nil
}

// until reads an expression and the token after it.
func (p *mathParser) until(closing string) (string, error) {
	inside, err := p.expression(false, closing)
	if err != nil {
		return "", err
	}
	return inside, p.expect(closing)
}

// argument reads what belongs to a command or a script: {..} or one atom.
func (p *mathParser) argument() (string, error) {
	token := p.peek()
	if token == "{" {
		p.pos++
		return p.until("}")
	}
	if len(token) > 1 && isDigit(rune(token[0])) {
		return "", errors.New("use braces around a multi-digit argument, e.g. x^{12}")
	}
	return p.atom()
}

// expression reads factors and operators up to one of stops, or up to "dx" if
// integral is set. Factors side by side are multiplied without a word: "2x" is
// "hai ích".
func (p *mathParser) expression(integral bool, stops ...string) (string, error) {
	if err := p.enter(); err != nil {
		return "", err
	}
	out, err := p.factor()
	if err != nil {
		return "", err
	}
	for {
		token := p.peek()
		if token == "" || slices.Contains(stops, token) || integral && p.atDifferential(stops) {
			break
		}
		if op, ok := mathOperators[token]; ok {
			p.pos++
			out += " " + op
		} else if token == "," {
			p.pos++
			out += ","
		}
		factor, err := p.factor()
		if err != nil {
			return "", err
		}
		out += " " + factor
	}
	p.depth--
	return out, nil
}

// atDifferential reports whether "dx" is next, and is the end.
func (p *mathParser) atDifferential(stops []string) bool {
	if _, ok := mathLetter(p.at(1)); !ok || p.peek() != "d" {
		return false
	}
	return p.at(2) == "" || slices.Contains(stops, p.at(2))
}

// inBrackets says the brackets of text, which is otherwise misheard.
func inBrackets(text string) string { return "mở ngoặc " + text + " đóng ngoặc" }

func readPower(exponent string) string {
	switch exponent {
	case "hai":
		return "bình phương"
	case "ba":
		return "lập phương"
	}
	return "mũ " + exponent
}

// factor reads an atom with its scripts and factorial.
func (p *mathParser) factor() (string, error) {
	out, err := p.atom()
	if err != nil {
		return "", err
	}
	seen := ""
	for p.peek() == "^" || p.peek() == "_" {
		op := p.peek()
		p.pos++
		if strings.Contains(seen, op) {
			return "", errors.New("repeated subscript or exponent requires explicit grouping")
		}
		seen += op
		start := p.pos
		value, err := p.argument()
		if err != nil {
			return "", err
		}
		if p.pos-start > 3 {
			value = inBrackets(value)
		}
		if op == "_" {
			out += " chỉ số " + value
		} else {
			out += " " + readPower(value)
		}
	}
	if p.peek() == "!" {
		p.pos++
		out += " giai thừa"
	}
	return out, nil
}

func (p *mathParser) atom() (string, error) {
	if err := p.enter(); err != nil {
		return "", err
	}
	defer func() { p.depth-- }()
	token, err := p.take()
	if err != nil {
		return "", err
	}
	if sign := map[string]string{"+": "dương ", "-": "âm ", `\pm`: "cộng trừ "}[token]; sign != "" {
		factor, err := p.factor()
		return sign + factor, err
	}
	if name, ok := mathLetter(token); ok {
		if strings.Contains("fgh", token) && p.peek() == "(" {
			p.pos++
			argument, err := p.until(")")
			return name + " của " + inBrackets(argument), err
		}
		return name, nil
	}
	if isDigit(rune(token[0])) {
		if i := strings.IndexAny(token, ".,"); i >= 0 {
			return readNumber(token[:i]) + " phẩy " + readDecimals(token[i+1:]), nil
		}
		return readNumber(token), nil
	}
	if name, ok := mathNames[token]; ok {
		return name, nil
	}
	if name, ok := mathFunctions[token]; ok {
		return p.function(name, token)
	}
	switch token {
	case `\frac`:
		over, err := p.argument()
		if err != nil {
			return "", err
		}
		under, err := p.argument()
		return "phân số, tử là " + over + ", mẫu là " + under + ", hết phân số", err
	case `\sqrt`, `\cbrt`:
		degree := "hai"
		if token == `\cbrt` {
			degree = "ba"
		}
		if p.peek() == "[" {
			p.pos++
			if degree, err = p.until("]"); err != nil {
				return "", err
			}
		}
		radicand, err := p.argument()
		return "căn bậc " + degree + " của " + radicand + ", hết căn", err
	case `\sum`, `\int`:
		return p.bigOperator(token)
	case "{":
		inside, err := p.until("}")
		return inBrackets(inside), err
	case "(", "[":
		return p.group(token)
	}
	return "", fmt.Errorf("unsupported mathematical token: %q", token)
}

// function reads what follows \sin and the like. A power right after the name is
// one of the function, as in sin^2(x), and in sin x^2 it is one of the argument.
func (p *mathParser) function(name, token string) (string, error) {
	if token == `\log` && p.peek() == "_" {
		p.pos++
		base, err := p.argument()
		if err != nil {
			return "", err
		}
		name += " cơ số " + base
	}
	power := ""
	if p.peek() == "^" {
		p.pos++
		var err error
		if power, err = p.argument(); err != nil {
			return "", err
		}
	}
	opening, start := p.peek(), p.pos
	read, limit := p.factor, 1
	if opening == "{" {
		read, limit = p.argument, 3
	}
	argument, err := read()
	if err != nil {
		return "", err
	}
	if p.pos-start > limit && opening != "(" && opening != "[" {
		argument = inBrackets(argument)
	}
	out := name + " của " + argument
	if power != "" {
		out = inBrackets(out) + " " + readPower(power)
	}
	return out, nil
}

// group reads what follows opening, which is "(" or "[": an expression in brackets
// or an interval.
func (p *mathParser) group(opening string) (string, error) {
	// "0,1" is one token, a number. It is two ends of an interval in "[0,1]", and in
	// "(0,1)" if that is next to an operator of sets.
	i := 0
	if p.peek() == "+" || p.peek() == "-" {
		i = 1
	}
	ofSets := func(token string) bool { return token == `\cup` || token == `\cap` }
	isSet := ofSets(p.at(i + 2))
	if p.pos > 1 {
		before := p.tokens[p.pos-2]
		isSet = isSet || ofSets(before) || before == `\in` || before == `\notin`
	}
	if end := p.at(i + 1); end == "]" || end == ")" && (opening == "[" || isSet) {
		if from, to, _ := strings.Cut(p.at(i), ","); from != "" && to != "" {
			p.tokens = slices.Replace(p.tokens, p.pos+i, p.pos+i+1, from, ";", to)
		}
	}

	left, err := p.expression(false, ",", ";", ")", "]")
	if err != nil {
		return "", err
	}
	if p.peek() != "," && p.peek() != ";" {
		closing := ")"
		if opening == "[" {
			closing = "]"
		}
		return inBrackets(left), p.expect(closing)
	}
	p.pos++
	right, err := p.expression(false, ")", "]", ",", ";")
	if err != nil {
		return "", err
	}
	end, err := p.take()
	if err != nil {
		return "", err
	}
	out := "từ " + left + " đến " + right
	switch opening + end {
	case "[]":
		return "đoạn " + out, nil
	case "()":
		return "khoảng " + out, nil
	case "[)":
		return "nửa khoảng " + out + ", đóng bên trái", nil
	case "(]":
		return "nửa khoảng " + out + ", đóng bên phải", nil
	}
	return "", errors.New("unclosed interval")
}

// bigOperator reads what follows \sum or \int.
func (p *mathParser) bigOperator(token string) (string, error) {
	bounds := map[string]string{}
	for p.peek() == "_" || p.peek() == "^" {
		op := p.peek()
		p.pos++
		value, err := p.argument()
		if err != nil {
			return "", err
		}
		if bounds[op] != "" {
			return "", errors.New("repeated operator bound")
		}
		bounds[op] = value
	}
	name := "tổng"
	if token == `\int` {
		name = "tích phân"
	}
	out := name
	switch len(bounds) {
	case 1:
		return "", errors.New("provide both lower and upper operator bounds")
	case 2:
		out += " từ " + bounds["_"] + " đến " + bounds["^"]
	}
	stops := []string{"}", ")", "]"}
	body, err := p.expression(token == `\int`, stops...)
	if err != nil {
		return "", err
	}
	out += " của " + body
	if token == `\int` {
		if !p.atDifferential(stops) {
			return "", errors.New("an integral must end with an explicit differential, e.g. dx")
		}
		variable, _ := mathLetter(p.at(1))
		p.pos += 2
		out += " theo " + variable
	}
	return out + ", hết " + name, nil
}

// readFormula reads one formula. A comma separates the ends of an interval, and a
// dot is the decimal mark.
func readFormula(formula string) (string, error) {
	p, err := newMathParser(formula)
	if err != nil {
		return "", err
	}
	return p.expression(false)
}

type mathDelimiter struct{ open, close string }

var mathDelimiters = []mathDelimiter{
	{"<math>", "</math>"}, {"$$", "$$"}, {"$", "$"}, {`\(`, `\)`}, {`\[`, `\]`},
}

// NormalizeMath puts into words the formulas of text that stand in <math>..</math>,
// $..$, $$..$$, \(..\) or \[..\], and leaves the rest as it is. It comes before any
// other step. A formula that it cannot read is an error, and then no text is
// returned. An amount such as "$50" is no formula.
func NormalizeMath(text string) (string, error) {
	text = strings.ToValidUTF8(text, "\ufffd")
	var out strings.Builder
	for text != "" {
		at, d := findFormula(text)
		if at < 0 {
			break
		}
		start := at + len(d.open)
		size := strings.Index(text[start:], d.close)
		if d.open == "$" {
			first, _ := nextRune(text, start)
			closed := false
			if size >= 0 {
				last, _ := lastRune(text[start:start+size], size)
				next, _ := nextRune(text, start+size+1)
				closed = !(size > 0 && unicode.IsSpace(last)) && !isDigit(next)
			}
			if unicode.IsSpace(first) || !closed && isDigit(first) {
				out.WriteString(text[:start])
				text = text[start:]
				continue
			}
			if !closed {
				size = -1
			}
		}
		if size < 0 {
			return "", fmt.Errorf("g2p: unclosed math delimiter: %s", d.open)
		}
		words, err := readFormula(text[start : start+size])
		if err != nil {
			return "", fmt.Errorf("g2p: %w", err)
		}
		out.WriteString(text[:at] + " " + words + " ")
		text = text[start+size+len(d.close):]
	}
	return out.String() + text, nil
}

// findFormula returns where the first formula starts, or -1. A backslash before a
// dollar sign makes it an ordinary one.
func findFormula(text string) (int, mathDelimiter) {
	for i := range len(text) {
		for _, d := range mathDelimiters {
			if strings.HasPrefix(text[i:], d.open) && !(d.open[0] == '$' && i > 0 && text[i-1] == '\\') {
				return i, d
			}
		}
	}
	return -1, mathDelimiter{}
}
