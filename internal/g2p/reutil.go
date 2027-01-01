package g2p

import (
	"sort"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"
)

// sea-g2p is a list of some 190 regular expressions, for two Rust crates: regex
// and, where a pattern looks around or back, fancy-regex. Go's package regexp has
// neither look-around nor a Unicode \w and \b. So this is a small backtracking
// engine that takes those patterns as they are and matches what the crates match.
//
//   - Alternatives and repeats are tried in the order of the pattern, and the first
//     way to match wins (leftmost-first, as in Perl).
//   - \w, \b, \d, \s and \p{..} are Unicode. (?i) is simple case folding.
//   - A loop that failed at a place of the text is not tried there again, so no
//     search takes exponential time. Yet it is not always linear in the text: a
//     look-ahead that matches is matched again from each place, which can make it
//     quadratic, and "x{1,15}" can look at each character 15 times, or 15 times 15
//     inside of another such repeat. Patterns with a back-reference have no such
//     memory: they give up after maxSteps (fancy-regex panics).
//   - What the syntax does not cover is an error, see resyntax.go.

// A regex is a compiled pattern. It is safe for concurrent use.
type regex struct {
	prog     []inst
	groups   int // with group 0, the whole match
	loops    int // loops whose failures are remembered
	backrefs bool

	// To look at few places of the text: a match starts with a byte of first,
	// unless nullable, and has a byte of need, unless that is nil.
	first    byteSet
	nullable bool
	need     *byteSet
}

// maxSteps is how often a search with a back-reference may turn back.
const maxSteps = 1_000_000

type opcode uint8

const (
	opMatch opcode = iota
	opLit          // the string lit
	opSet          // one character of set
	opRun          // min to max characters of set; max < 0 means no limit
	opSplit        // go on, or else at n; the other way round if lazy
	opAlt          // the alternatives of alts
	opJump         // go on at n
	opSave         // remember the position in captures[n]
	opRef          // the text between captures[n] and captures[n+1]
	opPeek         // the next character, or the previous one if behind, is (not) in set
	opLook         // the program up to n matches here, or back characters before
	opTextStart
	opTextEnd
	opLineStart
	opLineEnd
	opWordBoundary
	opNotWordBoundary
)

type inst struct {
	op                 opcode
	lazy, behind, neg  bool
	n                  int
	min, max           int
	back               int
	loop               int // its number if failures are remembered, or -1
	loopsFrom, loopsTo int // the loops inside of a look-ahead
	set                *runeSet
	lit                string
	alts               *altTable
}

// An altTable lists the alternatives worth trying for each next byte.
type altTable struct {
	byByte [256]uint16
	lists  [][]int // places in the program
	atEnd  []int   // at the end of the text
}

// mustCompile is for the patterns of this package, which are constants or made
// from its tables.
func mustCompile(pattern string) *regex {
	re, err := compile(pattern)
	if err != nil {
		panic(err)
	}
	return re
}

// builders make all that onFirstUse has put off.
var builders []func()

// onFirstUse puts off building a pattern or a table of this package until it is
// needed, so that a program that reads no text does not wait for it.
func onFirstUse[T any](build func() T) func() T {
	get := sync.OnceValue(build)
	builders = append(builders, func() { get() })
	return get
}

// prepare builds what is not built yet.
func prepare() {
	for _, build := range builders {
		build()
	}
}

// lazy is mustCompile on the first use.
func lazy(pattern string) func() *regex {
	return onFirstUse(func() *regex { return mustCompile(pattern) })
}

// quoteMeta escapes what has a meaning in a pattern, as regex::escape does.
func quoteMeta(s string) string {
	var b strings.Builder
	for i := range len(s) {
		if strings.IndexByte(`\.+*?()|[]{}^$#&-~`, s[i]) >= 0 {
			b.WriteByte('\\')
		}
		b.WriteByte(s[i])
	}
	return b.String()
}

// captures is one match. It is only valid during the call that gets it.
type captures struct {
	src string // the text that was searched
	loc []int  // start and end of each group; -1 if it took no part
	// fields are the words of src, from white space to white space. They are looked for
	// once, when they are first asked for: a long text can have thousands of matches
	// that ask for the words around them.
	fields []field
}

type span struct{ start, end int }

// A field is where a word is, and where the parts of it are that a word has.
type field struct{ text, letters, bare span }

// A word is the text between two white spaces. Of one that a match is in, letters and
// bare have only what is on one side of the match.
type word struct {
	text    string // all of it
	letters string // from the first letter or digit to the last one
	bare    string // without the wordMarks at both ends
}

// wordMarks are those around a word that may be a sign, such as "+".
const wordMarks = ",.!?;()[]{}"

// group returns the text of group i. ok is false if the group took no part in
// the match; the text is "" then.
func (c *captures) group(i int) (text string, ok bool) {
	if c.loc[2*i] < 0 || c.loc[2*i+1] < 0 {
		return "", false
	}
	return c.src[c.loc[2*i]:c.loc[2*i+1]], true
}

// text is group without ok.
func (c *captures) text(i int) string {
	s, _ := c.group(i)
	return s
}

// start and end are byte offsets in the searched text, or -1.
func (c *captures) start(i int) int { return c.loc[2*i] }
func (c *captures) end(i int) int   { return c.loc[2*i+1] }

// before and after are the text around the match.
func (c *captures) before() string { return c.src[:c.loc[0]] }
func (c *captures) after() string  { return c.src[c.loc[1]:] }

// words returns the fields.
func (c *captures) words() []field {
	if len(c.fields) > 0 {
		return c.fields
	}
	start := -1
	add := func(end int) {
		all := span{start, end}
		c.fields = append(c.fields, field{all, trimSpan(c.src, all, notAlphanumeric), trimSpan(c.src, all, isWordMark)})
		start = -1
	}
	for i, r := range c.src {
		switch isSpace := unicode.IsSpace(r); {
		case isSpace && start >= 0:
			add(i)
		case !isSpace && start < 0:
			start = i
		}
	}
	if start >= 0 {
		add(len(c.src))
	}
	return c.fields
}

func notAlphanumeric(r rune) bool { return !isAlphanumeric(r) }
func isWordMark(r rune) bool      { return strings.ContainsRune(wordMarks, r) }

// trimSpan is strings.TrimFunc for a part of text.
func trimSpan(text string, s span, isMark func(rune) bool) span {
	rest := strings.TrimLeftFunc(text[s.start:s.end], isMark)
	start := s.end - len(rest)
	return span{start, start + len(strings.TrimRightFunc(rest, isMark))}
}

// wordBefore returns a word to the left of the match, where 0 is the next one, which the
// match may start in. It is empty if there are not that many.
func (c *captures) wordBefore(i int) word {
	words, match := c.words(), c.start(0)
	i = sort.Search(len(words), func(i int) bool { return words[i].text.start >= match }) - 1 - i
	if i < 0 {
		return word{}
	}
	return c.cut(words[i], 0, match)
}

// wordAfter is wordBefore for the right side.
func (c *captures) wordAfter(i int) word {
	words, match := c.words(), c.end(0)
	i += sort.Search(len(words), func(i int) bool { return words[i].text.end > match })
	if i >= len(words) {
		return word{}
	}
	return c.cut(words[i], match, len(c.src))
}

// cut returns a word with what letters and bare have from one place of the text to
// another. It trims only the end that it cuts, up to the next letter, and never looks at
// the whole word again: that can be as long as the text, with a match every few
// characters.
func (c *captures) cut(f field, from, to int) word {
	part := func(s span, isMark func(rune) bool) string {
		s.start, s.end = max(s.start, from), min(s.end, to)
		if s.start >= s.end {
			return ""
		}
		s = trimSpan(c.src, s, isMark)
		return c.src[s.start:s.end]
	}
	return word{
		text:    c.src[f.text.start:f.text.end],
		letters: part(f.letters, notAlphanumeric),
		bare:    part(f.bare, isWordMark),
	}
}

// match reports whether text has a match.
func (re *regex) match(text string) bool {
	_, _, ok := re.find(text)
	return ok
}

// find returns the byte offsets of the first match.
func (re *regex) find(text string) (start, end int, ok bool) {
	re.each(text, func(c *captures) bool {
		start, end, ok = c.loc[0], c.loc[1], true
		return false
	})
	return start, end, ok
}

// findAll returns the text of every match.
func (re *regex) findAll(text string) []string {
	var out []string
	re.each(text, func(c *captures) bool {
		out = append(out, c.text(0))
		return true
	})
	return out
}

// replaceAll puts template in place of every match. $1 or ${1} in it is the text
// of group 1, and $$ is a dollar sign.
//
// Rust reads the longest name after '$', so "$1a" is the group called "1a", which
// is always empty. fancy-regex even counts letters such as 'đ'. As that is never
// meant, it panics here; write ${1}a.
func (re *regex) replaceAll(text, template string) string {
	parts := parseTemplate(template, re.groups)
	return re.replace(text, -1, func(b *strings.Builder, c *captures) { parts.expand(b, c) })
}

// replaceFirst is replaceAll for the first match only.
func (re *regex) replaceFirst(text, template string) string {
	parts := parseTemplate(template, re.groups)
	return re.replace(text, 1, func(b *strings.Builder, c *captures) { parts.expand(b, c) })
}

// replaceAllFunc puts what f returns in place of every match.
func (re *regex) replaceAllFunc(text string, f func(*captures) string) string {
	return re.replace(text, -1, func(b *strings.Builder, c *captures) { b.WriteString(f(c)) })
}

func (re *regex) replace(text string, limit int, f func(*strings.Builder, *captures)) string {
	var b strings.Builder
	last, n := 0, 0
	re.each(text, func(c *captures) bool {
		if n == 0 {
			b.Grow(len(text) + len(text)/4)
		}
		b.WriteString(text[last:c.start(0)])
		f(&b, c)
		last = c.end(0)
		n++
		return n != limit
	})
	if n == 0 {
		return text
	}
	b.WriteString(text[last:])
	return b.String()
}

// A template is text and groups in turns: a literal, then the group if it is
// not negative.
type template []templatePart

type templatePart struct {
	lit   string
	group int
}

func parseTemplate(s string, groups int) template {
	var t template
	for {
		i := strings.IndexByte(s, '$')
		if i < 0 {
			return append(t, templatePart{s, -1})
		}
		lit, rest := s[:i], s[i+1:]
		if strings.HasPrefix(rest, "$") {
			t, s = append(t, templatePart{s[:i+1], -1}), rest[1:]
			continue
		}
		name, after, closed := "", "", true
		if strings.HasPrefix(rest, "{") {
			name, after, closed = strings.Cut(rest[1:], "}")
		} else {
			after = strings.TrimLeftFunc(rest, func(r rune) bool { return r == '_' || isAlphanumeric(r) })
			name = rest[:len(rest)-len(after)]
		}
		n, ok := number(name)
		if !ok || !closed || n >= groups {
			panic("g2p: no group " + name + " for the template " + s)
		}
		t, s = append(t, templatePart{lit, n}), after
	}
}

func (t template) expand(b *strings.Builder, c *captures) {
	for _, p := range t {
		b.WriteString(p.lit)
		if p.group >= 0 {
			b.WriteString(c.text(p.group))
		}
	}
}

// each calls f for every match from left to right, until f returns false. As in
// both crates a match starts where the last one ended or later, and an empty one
// does not touch the last one.
func (re *regex) each(text string, f func(*captures) bool) {
	if re.need != nil && !re.need.in(text) {
		return
	}
	m := matchers.Get().(*matcher)
	m.reset(re, text)
	last := -1
	for start := 0; start <= len(text) && m.search(start); {
		from, to := m.loc[0], m.loc[1]
		start = to
		if from == to {
			_, n := utf8.DecodeRuneInString(text[to:])
			start += max(n, 1)
		}
		m.forgetAt(start)
		if from == to && to == last {
			continue
		}
		last = to
		if !f(&m.captures) {
			break
		}
	}
	m.captures.src, m.captures.fields, m.re = "", m.captures.fields[:0], nil
	matchers.Put(m)
}

func (b *byteSet) in(text string) bool {
	for i := range len(text) {
		if b.contains(text[i]) {
			return true
		}
	}
	return false
}

var matchers = sync.Pool{New: func() any { return new(matcher) }}

// A matcher runs the program of re on one text.
type matcher struct {
	captures
	re    *regex
	stack []choice
	steps int

	// failed has a bit for each loop and place of the text. It is set once the
	// loop was tried there: as what it is tried for can only work out once, the
	// bit means "failed" whenever someone gets to look at it. It is empty until
	// the first search that needs it.
	failed []uint64
	words  int // for each loop
	reach  int // the last place whose bits were set
}

// A choice is something to do when the match has to go back.
type choice struct {
	kind         choiceKind
	pc, pos, arg int
}

type choiceKind uint8

const (
	goOn            choiceKind = iota // at pc and pos
	nextAlternative                   // of the opAlt at pc: number arg
	shorterRun                        // of the opRun at pc, which ended at pos and can end at arg
	longerRun                         // the same if lazy; it can take up to arg more, or any number if arg < 0
	undoSave                          // the capture of the opSave at pc was pos
)

func (m *matcher) reset(re *regex, text string) {
	m.re, m.src = re, text
	if cap(m.loc) < 2*re.groups {
		m.loc = make([]int, 2*re.groups)
	}
	m.loc = m.loc[:2*re.groups]
	m.failed = m.failed[:0]
	m.words = len(text)/64 + 1
}

// forgetAt makes the loops free to match at pos, where the last match ended and
// the next one can start.
func (m *matcher) forgetAt(pos int) {
	if pos > len(m.src) {
		return
	}
	for w := pos / 64; w < len(m.failed); w += m.words {
		m.failed[w] &^= 1 << (pos % 64)
	}
}

// search finds the first match that starts at start or later.
func (m *matcher) search(start int) bool {
	m.steps = 0
	for pos := start; ; {
		if !m.re.nullable {
			for pos < len(m.src) && !m.re.first.contains(m.src[pos]) {
				pos++
			}
			if pos == len(m.src) {
				return false
			}
		}
		if n := m.re.loops * m.words; len(m.failed) < n {
			if cap(m.failed) < n {
				m.failed = make([]uint64, n)
			}
			m.failed = m.failed[:n]
			clear(m.failed)
		}
		for i := range m.loc {
			m.loc[i] = -1
		}
		m.stack = m.stack[:0]
		if matched := m.run(0, pos); m.gaveUp() {
			return false
		} else if matched {
			return true
		}
		if pos >= len(m.src) {
			return false
		}
		_, n := utf8.DecodeRuneInString(m.src[pos:])
		pos += n
	}
}

// run matches the program from pc on with the text from pos on.
func (m *matcher) run(pc, pos int) bool {
	text, prog := m.src, m.re.prog
	base := len(m.stack)
	for {
		in := &prog[pc]
		ok := true
		switch in.op {
		case opMatch:
			return true
		case opLit:
			if ok = strings.HasPrefix(text[pos:], in.lit); ok {
				pos += len(in.lit)
			}
		case opSet:
			r, n := nextRune(text, pos)
			ok = n > 0 && in.set.contains(r)
			pos += n
		case opRun:
			pos, ok = m.startRun(pc, pos)
		case opSplit:
			if ok = !m.tried(in.loop, pos); ok && in.lazy {
				m.push(goOn, pc+1, pos, 0)
				pc = in.n
				continue
			} else if ok {
				m.push(goOn, in.n, pos, 0)
			}
		case opAlt:
			if pc, ok = m.alternative(pc, pos, 0); ok {
				continue
			}
		case opJump:
			pc = in.n
			continue
		case opSave:
			m.push(undoSave, pc, m.loc[in.n], 0)
			m.loc[in.n] = pos
		case opRef:
			if ok = m.loc[in.n] >= 0 && m.loc[in.n+1] >= 0; ok {
				ref := text[m.loc[in.n]:m.loc[in.n+1]]
				ok = strings.HasPrefix(text[pos:], ref)
				pos += len(ref)
			}
		case opPeek:
			var r rune
			var n int
			if in.behind {
				r, n = lastRune(text, pos)
			} else {
				r, n = nextRune(text, pos)
			}
			ok = (n > 0 && in.set.contains(r)) != in.neg
		case opLook:
			if ok = m.look(pc, pos) != in.neg; ok {
				pc = in.n
				continue
			}
		case opTextStart:
			ok = pos == 0
		case opTextEnd:
			ok = pos == len(text)
		case opLineStart:
			ok = pos == 0 || text[pos-1] == '\n'
		case opLineEnd:
			ok = pos == len(text) || text[pos] == '\n'
		case opWordBoundary, opNotWordBoundary:
			a, _ := lastRune(text, pos)
			b, _ := nextRune(text, pos)
			ok = (isWordRune(a) != isWordRune(b)) == (in.op == opWordBoundary)
		}
		if ok {
			pc++
			continue
		}
		if pc, pos, ok = m.back(base); !ok {
			return false
		}
	}
}

// back goes back to the last choice above base and returns where to go on.
func (m *matcher) back(base int) (pc, pos int, ok bool) {
	if m.steps++; m.gaveUp() {
		m.stack = m.stack[:base]
		return 0, 0, false
	}
	for len(m.stack) > base {
		top := &m.stack[len(m.stack)-1]
		in := &m.re.prog[top.pc]
		switch c := *top; c.kind {
		case goOn:
			m.pop()
			return c.pc, c.pos, true
		case nextAlternative:
			m.pop()
			if pc, ok := m.alternative(c.pc, c.pos, c.arg); ok {
				return pc, c.pos, true
			}
		case undoSave:
			m.loc[in.n] = c.pos
			m.pop()
		case shorterRun:
			_, n := lastRune(m.src, c.pos)
			if top.pos -= n; top.pos <= c.arg {
				m.pop()
			}
			return c.pc + 1, c.pos - n, true
		case longerRun:
			r, n := nextRune(m.src, c.pos)
			if c.arg != 0 && n > 0 && in.set.contains(r) && !m.tried(in.loop, c.pos+n) {
				top.pos += n
				top.arg--
				return c.pc + 1, top.pos, true
			}
			m.pop()
		}
	}
	return 0, 0, false
}

func (m *matcher) push(kind choiceKind, pc, pos, arg int) {
	m.stack = append(m.stack, choice{kind, pc, pos, arg})
}

func (m *matcher) pop() { m.stack = m.stack[:len(m.stack)-1] }

func (m *matcher) gaveUp() bool { return m.re.backrefs && m.steps > maxSteps }

// tried reports whether the loop was tried at pos before, and notes that it is now.
func (m *matcher) tried(loop, pos int) bool {
	if loop < 0 {
		return false
	}
	w, bit := &m.failed[loop*m.words+pos/64], uint64(1)<<(pos%64)
	if *w&bit != 0 {
		return true
	}
	*w |= bit
	m.reach = max(m.reach, pos)
	return false
}

// startRun matches the opRun at pc and returns where its first try ends.
func (m *matcher) startRun(pc, pos int) (int, bool) {
	in := &m.re.prog[pc]
	for range in.min {
		r, n := nextRune(m.src, pos)
		if n == 0 || !in.set.contains(r) {
			return pos, false
		}
		pos += n
	}
	if m.tried(in.loop, pos) {
		return pos, false
	}
	left := in.max - in.min // below 0, so that it never gets to 0, without a limit
	if in.lazy {
		m.push(longerRun, pc, pos, left)
		return pos, true
	}
	shortest := pos
	for ; left != 0; left-- {
		r, n := nextRune(m.src, pos)
		// If the loop failed at the next place, so did all longer runs.
		if n == 0 || !in.set.contains(r) || m.tried(in.loop, pos+n) {
			break
		}
		pos += n
	}
	if pos > shortest {
		m.push(shorterRun, pc, pos, shortest)
	}
	return pos, true
}

// alternative returns the program of the alternative number i of the opAlt at pc,
// among those that can match at pos.
func (m *matcher) alternative(pc, pos, i int) (int, bool) {
	alts := m.re.prog[pc].alts
	list := alts.atEnd
	if pos < len(m.src) {
		list = alts.lists[alts.byByte[m.src[pos]]]
	}
	if i >= len(list) {
		return 0, false
	}
	if i+1 < len(list) {
		m.push(nextAlternative, pc, pos, i+1)
	}
	return list[i], true
}

// look reports whether the program inside of the opLook at pc matches.
func (m *matcher) look(pc, pos int) bool {
	in := &m.re.prog[pc]
	for range in.back {
		_, n := lastRune(m.src, pos)
		if n == 0 {
			return false
		}
		pos -= n
	}
	base, reach := len(m.stack), m.reach
	m.reach = pos
	ok := m.run(pc+1, pos)
	if ok {
		// Its loops worked out, so they are free to match here again.
		for l := in.loopsFrom; l < in.loopsTo; l++ {
			clear(m.failed[l*m.words+pos/64 : l*m.words+m.reach/64+1])
		}
		// It is not tried in another way, but its captures count, and are
		// undone when the match goes back to before it.
		choices := m.stack[base:]
		m.stack = m.stack[:base]
		for _, c := range choices {
			if c.kind == undoSave {
				m.stack = append(m.stack, c)
			}
		}
	}
	m.reach = max(m.reach, reach)
	return ok
}

// nextRune returns the character at pos and its length, which is 0 at the end.
func nextRune(s string, pos int) (rune, int) {
	if pos < len(s) && s[pos] < utf8.RuneSelf {
		return rune(s[pos]), 1
	}
	r, n := utf8.DecodeRuneInString(s[pos:])
	return r, n
}

// lastRune returns the character before pos and its length, which is 0 at the
// start.
func lastRune(s string, pos int) (rune, int) {
	if pos > 0 && s[pos-1] < utf8.RuneSelf {
		return rune(s[pos-1]), 1
	}
	return utf8.DecodeLastRuneInString(s[:pos])
}
