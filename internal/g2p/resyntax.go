package g2p

import (
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"
)

// This file reads a pattern and writes the program that the matcher in
// reutil.go runs.

const (
	maxRepeat  = 1000
	maxProgram = 20_000
)

type nodeKind uint8

const (
	nodeEmpty  nodeKind = iota
	nodeLit             // the character r
	nodeSet             // one character of set
	nodeCat             // subs in a row
	nodeAlt             // the first of subs that leads to a match
	nodeRepeat          // subs[0], min to max times; max < 0 means no limit
	nodeGroup           // subs[0], captured as group n
	nodeAssert          // the assertion op
	nodeLook            // subs[0] must (not) match here, or up to here if behind
	nodeRef             // the text of group n again
)

type node struct {
	kind        nodeKind
	op          opcode
	r           rune
	n           int
	min, max    int
	lazy        bool
	behind, neg bool
	set         *runeSet
	subs        []*node
}

type flags struct{ fold, dotAll, multiLine, verbose bool }

type parser struct {
	src    string
	pos    int
	flags  flags
	groups int          // groups opened so far
	closed map[int]bool // groups that a back-reference can name
	refs   bool
}

func compile(pattern string) (*regex, error) {
	if !utf8.ValidString(pattern) {
		return nil, fmt.Errorf("g2p: pattern %q is not UTF-8", pattern)
	}
	p := &parser{src: pattern, closed: map[int]bool{}}
	n, err := p.alternation()
	if err == nil && p.pos < len(p.src) {
		err = errors.New("')' without '('")
	}
	if err != nil {
		return nil, fmt.Errorf("g2p: pattern %q, at byte %d: %w", pattern, p.pos, err)
	}
	c := &compiler{memo: !p.refs}
	c.emit(inst{op: opSave, n: 0})
	c.node(n)
	c.emit(inst{op: opSave, n: 1})
	c.emit(inst{op: opMatch})
	if c.err != nil {
		return nil, fmt.Errorf("g2p: pattern %q: %w", pattern, c.err)
	}
	re := &regex{prog: c.prog, groups: p.groups + 1, loops: c.loops, backrefs: p.refs}
	re.first, re.nullable = firstBytes(n)
	if need, ok := neededBytes(n); ok {
		re.need = &need
	}
	return re, nil
}

func (p *parser) more() bool { return p.pos < len(p.src) }

// peek returns the next byte, or 0 at the end.
func (p *parser) peek() byte {
	if p.more() {
		return p.src[p.pos]
	}
	return 0
}

func (p *parser) take(prefix string) bool {
	if strings.HasPrefix(p.src[p.pos:], prefix) {
		p.pos += len(prefix)
		return true
	}
	return false
}

func (p *parser) next() rune {
	r, n := utf8.DecodeRuneInString(p.src[p.pos:])
	p.pos += n
	return r
}

// skipVerbose skips what the flag x makes meaningless: spaces, and comments from '#'
// to the end of the line. In a class both stand for themselves, as in fancy-regex.
// The crate regex skips them there too, but all patterns of sea-g2p with this flag
// are for fancy-regex.
func (p *parser) skipVerbose() {
	for p.flags.verbose && p.more() {
		switch p.peek() {
		case ' ', '\t', '\r', '\n':
			p.pos++
		case '#':
			if i := strings.IndexByte(p.src[p.pos:], '\n'); i >= 0 {
				p.pos += i + 1
			} else {
				p.pos = len(p.src)
			}
		default:
			return
		}
	}
}

// alternation reads up to ')' or the end.
func (p *parser) alternation() (*node, error) {
	var alts []*node
	for {
		n, err := p.sequence()
		if err != nil {
			return nil, err
		}
		alts = append(alts, n)
		if !p.take("|") {
			break
		}
	}
	if len(alts) == 1 {
		return alts[0], nil
	}
	return &node{kind: nodeAlt, subs: alts}, nil
}

func (p *parser) sequence() (*node, error) {
	var subs []*node
	for {
		p.skipVerbose()
		if c := p.peek(); !p.more() || c == '|' || c == ')' {
			break
		}
		n, err := p.atom()
		if err != nil {
			return nil, err
		}
		if n, err = p.repeat(n); err != nil {
			return nil, err
		}
		if n.kind != nodeEmpty {
			subs = append(subs, n)
		}
	}
	switch len(subs) {
	case 0:
		return &node{}, nil
	case 1:
		return subs[0], nil
	}
	return &node{kind: nodeCat, subs: subs}, nil
}

// repeat reads the operator after n, if there is one.
func (p *parser) repeat(n *node) (*node, error) {
	p.skipVerbose()
	lo, hi, ok, err := p.count()
	if !ok || err != nil {
		return n, err
	}
	if n.kind == nodeEmpty || n.kind == nodeAssert || n.kind == nodeLook {
		return nil, errors.New("nothing to repeat")
	}
	if hi < 0 {
		if canBeEmpty(n) {
			// The crates disagree on what such a loop captures.
			return nil, errors.New("endless repeat of something that can be empty")
		}
	}
	out := &node{kind: nodeRepeat, min: lo, max: hi, lazy: p.take("?"), subs: []*node{n}}
	p.skipVerbose()
	if strings.IndexByte("*+?{", p.peek()) >= 0 && p.more() {
		return nil, errors.New("repeat of a repeat")
	}
	return out, nil
}

func (p *parser) count() (lo, hi int, ok bool, err error) {
	switch {
	case p.take("*"):
		return 0, -1, true, nil
	case p.take("+"):
		return 1, -1, true, nil
	case p.take("?"):
		return 0, 1, true, nil
	case !p.take("{"):
		return 0, 0, false, nil
	}
	body, rest, found := strings.Cut(p.src[p.pos:], "}")
	from, to, isRange := strings.Cut(body, ",")
	lo, okLo := number(from)
	hi, okHi := lo, true
	if isRange && to == "" {
		hi = -1
	} else if isRange {
		hi, okHi = number(to)
	}
	if !found || !okLo || !okHi || hi >= 0 && lo > hi {
		return 0, 0, false, errors.New("bad repeat count")
	}
	p.pos = len(p.src) - len(rest)
	return lo, hi, true, nil
}

// number reads a decimal number without sign of at most maxRepeat.
func number(s string) (int, bool) {
	n, err := strconv.ParseUint(s, 10, 32)
	return int(n), err == nil && n <= maxRepeat
}

func (p *parser) atom() (*node, error) {
	switch c := p.peek(); c {
	case '(':
		return p.group()
	case '[':
		set, err := p.class()
		if err != nil {
			return nil, err
		}
		return &node{kind: nodeSet, set: set}, nil
	case '\\':
		return p.escape()
	case '*', '+', '?':
		return nil, errors.New("nothing to repeat")
	case '{':
		return nil, errors.New("'{' without an escape")
	}
	switch r := p.next(); r {
	case '.':
		if p.flags.dotAll {
			return &node{kind: nodeSet, set: (&runeSet{}).negated()}, nil
		}
		return &node{kind: nodeSet, set: newRuneSet([]runeRange{{'\n', '\n'}}).negated()}, nil
	case '^':
		if p.flags.multiLine {
			return &node{kind: nodeAssert, op: opLineStart}, nil
		}
		return &node{kind: nodeAssert, op: opTextStart}, nil
	case '$':
		if p.flags.multiLine {
			return &node{kind: nodeAssert, op: opLineEnd}, nil
		}
		return &node{kind: nodeAssert, op: opTextEnd}, nil
	default:
		return p.literal(r), nil
	}
}

func (p *parser) literal(r rune) *node {
	if p.flags.fold && unicode.SimpleFold(r) != r {
		return &node{kind: nodeSet, set: newRuneSet([]runeRange{{r, r}}).folded()}
	}
	return &node{kind: nodeLit, r: r}
}

// group reads what starts with '('. Flags that are set inside it end with it.
func (p *parser) group() (*node, error) {
	p.pos++
	outer := p.flags
	n := &node{kind: nodeLook}
	switch {
	case p.take("?="):
	case p.take("?!"):
		n.neg = true
	case p.take("?<="):
		n.behind = true
	case p.take("?<!"):
		n.behind, n.neg = true, true
	case strings.HasPrefix(p.src[p.pos:], "?P<") || !strings.HasPrefix(p.src[p.pos:], "?"):
		if p.take("?P<") {
			name, rest, ok := strings.Cut(p.src[p.pos:], ">")
			if !ok || !isName(name) {
				return nil, errors.New("bad group name")
			}
			p.pos = len(p.src) - len(rest)
		}
		p.groups++
		n = &node{kind: nodeGroup, n: p.groups}
	default:
		p.pos++
		scoped, err := p.setFlags()
		if err != nil {
			return nil, err
		}
		if !scoped {
			return &node{}, nil
		}
		n = nil
	}
	sub, err := p.alternation()
	if err != nil {
		return nil, err
	}
	if !p.take(")") {
		return nil, errors.New("'(' without ')'")
	}
	p.flags = outer
	if n == nil {
		return sub, nil
	}
	if n.kind == nodeGroup {
		p.closed[n.n] = true
	}
	n.subs = []*node{sub}
	return n, nil
}

func isName(s string) bool {
	for i := range len(s) {
		if c := s[i]; c != '_' && (c < 'a' || c > 'z') && (c < 'A' || c > 'Z') && (c < '0' || c > '9' || i == 0) {
			return false
		}
	}
	return s != ""
}

// setFlags reads flags such as i or s-m up to ')', or up to ':' if they are for
// one group only.
func (p *parser) setFlags() (scoped bool, err error) {
	on := true
	for p.more() {
		c := p.peek()
		p.pos++
		switch {
		case c == 'i':
			p.flags.fold = on
		case c == 's':
			p.flags.dotAll = on
		case c == 'm':
			p.flags.multiLine = on
		case c == 'x':
			p.flags.verbose = on
		case c == '-' && on:
			on = false
		case c == ':' && p.src[p.pos-2] != '-':
			return true, nil
		case c == ')' && p.src[p.pos-2] != '-' && p.src[p.pos-2] != '?':
			return false, nil
		default:
			return false, errors.New("unknown group or flag")
		}
	}
	return false, errors.New("'(' without ')'")
}

// escape reads what starts with '\' outside of a class.
func (p *parser) escape() (*node, error) {
	switch c := p.src[p.pos+1:]; {
	case c == "":
		return nil, errors.New("'\\' at the end")
	case c[0] == 'b' || c[0] == 'B':
		if strings.HasPrefix(c[1:], "{") {
			return nil, errors.New("unknown escape")
		}
		p.pos += 2
		if c[0] == 'b' {
			return &node{kind: nodeAssert, op: opWordBoundary}, nil
		}
		return &node{kind: nodeAssert, op: opNotWordBoundary}, nil
	case c[0] >= '1' && c[0] <= '9':
		digits := c[:len(c)-len(strings.TrimLeft(c, "0123456789"))]
		n, ok := number(digits)
		if !ok || !p.closed[n] {
			return nil, errors.New("back-reference to a group that is not there or not closed")
		}
		p.pos += 1 + len(digits)
		p.refs = true
		return &node{kind: nodeRef, n: n}, nil
	}
	set, r, err := p.escaped()
	if err != nil {
		return nil, err
	}
	if set != nil {
		return &node{kind: nodeSet, set: set}, nil
	}
	return p.literal(r), nil
}

// escaped reads an escape that means the same in a class and outside: a set of
// characters or, if set is nil, one character.
func (p *parser) escaped() (set *runeSet, r rune, err error) {
	p.pos++
	if !p.more() {
		return nil, 0, errors.New("'\\' at the end")
	}
	c := p.next()
	switch c {
	case 'w':
		return wordSet(), 0, nil
	case 'W':
		return wordSet().negated(), 0, nil
	case 'd':
		return digitSet(), 0, nil
	case 'D':
		return digitSet().negated(), 0, nil
	case 's':
		return spaceSet(), 0, nil
	case 'S':
		return spaceSet().negated(), 0, nil
	case 'p', 'P':
		name, rest, ok := strings.Cut(p.src[p.pos:], "}")
		name, braces := strings.CutPrefix(name, "{")
		table := unicode.Categories[name]
		if !ok || !braces || table == nil || strings.IndexByte("LMNPSZ", name[0]) < 0 {
			return nil, 0, errors.New("unknown character category")
		}
		p.pos = len(p.src) - len(rest)
		set := setOfTables(table)
		if p.flags.fold {
			set = set.folded()
		}
		if c == 'P' {
			set = set.negated()
		}
		return set, 0, nil
	case 'x':
		r, err := p.hex(2)
		return nil, r, err
	case 'u':
		r, err := p.hex(4)
		return nil, r, err
	case 'n':
		return nil, '\n', nil
	case 'r':
		return nil, '\r', nil
	case 't':
		return nil, '\t', nil
	}
	if c > ' ' && c < 0x7f && c != '<' && c != '>' && !isAlphanumeric(c) || c == ' ' && p.flags.verbose {
		return nil, c, nil
	}
	return nil, 0, errors.New("unknown escape")
}

// hex reads the digits of \x41 or \u1eb1, or the {1eb1} of either.
func (p *parser) hex(digits int) (rune, error) {
	s := p.src[p.pos:]
	n := digits
	if p.take("{") {
		s, n = s[1:], strings.IndexByte(s[1:], '}')
		digits = n + 1
	}
	if n < 1 || n > len(s) {
		return 0, errors.New("bad hexadecimal escape")
	}
	v, err := strconv.ParseUint(s[:n], 16, 32)
	if r := rune(v); err == nil && v <= unicode.MaxRune && utf8.ValidRune(r) {
		p.pos += digits
		return r, nil
	}
	return 0, errors.New("bad hexadecimal escape")
}

// class reads what starts with '['. Classes inside of classes and the operators
// &&, -- and ~~ of the crates are errors, as no pattern uses them.
func (p *parser) class() (*runeSet, error) {
	p.pos++
	neg := p.take("^")
	var ranges []runeRange
	for first := true; ; first = false {
		rest := p.src[p.pos:]
		switch {
		case rest == "":
			return nil, errors.New("'[' without ']'")
		case rest[0] == ']' && !first:
			p.pos++
			set := newRuneSet(ranges)
			if p.flags.fold {
				set = set.folded()
			}
			if neg {
				set = set.negated()
			}
			return set, nil
		case rest[0] == ']' || rest[0] == '[':
			return nil, errors.New("bracket in a class without an escape")
		case strings.HasPrefix(rest, "&&"), strings.HasPrefix(rest, "--"), strings.HasPrefix(rest, "~~"):
			return nil, errors.New("class operator")
		}
		set, lo, err := p.classItem()
		if err != nil {
			return nil, err
		}
		isRange := len(p.src) > p.pos+1 && p.src[p.pos] == '-' && p.src[p.pos+1] != ']'
		if set != nil {
			if isRange {
				return nil, errors.New("range that starts with a set")
			}
			ranges = append(ranges, set.ranges...)
			continue
		}
		hi := lo
		if isRange {
			p.pos++
			if set, hi, err = p.classItem(); err != nil {
				return nil, err
			}
			if set != nil || hi < lo {
				return nil, errors.New("bad range")
			}
		}
		ranges = append(ranges, runeRange{lo, hi})
	}
}

func (p *parser) classItem() (*runeSet, rune, error) {
	if p.peek() == '\\' {
		return p.escaped()
	}
	return nil, p.next(), nil
}

// canBeEmpty reports whether n can match without moving on in the text. That of
// firstBytes is another question: (?=a) needs an 'a' and yet is empty.
func canBeEmpty(n *node) bool {
	switch n.kind {
	case nodeLit, nodeSet:
		return false
	case nodeGroup:
		return canBeEmpty(n.subs[0])
	case nodeRepeat:
		return n.min == 0 || canBeEmpty(n.subs[0])
	case nodeCat:
		return !slices.ContainsFunc(n.subs, func(sub *node) bool { return !canBeEmpty(sub) })
	case nodeAlt:
		return slices.ContainsFunc(n.subs, canBeEmpty)
	}
	return true // assertions, and a back-reference, whose group may be empty
}

// A byteSet holds the first bytes of characters. An empty one holds none.
type byteSet [4]uint64

func (b *byteSet) add(c byte)           { b[c/64] |= 1 << (c % 64) }
func (b *byteSet) contains(c byte) bool { return b[c/64]>>(c%64)&1 != 0 }

func (b byteSet) union(c byteSet) byteSet {
	for i := range b {
		b[i] |= c[i]
	}
	return b
}

func (b byteSet) intersection(c byteSet) byteSet {
	for i := range b {
		b[i] &= c[i]
	}
	return b
}

func (n *node) runes() *runeSet {
	if n.kind == nodeLit {
		return newRuneSet([]runeRange{{n.r, n.r}})
	}
	return n.set
}

// leadBytes returns the first bytes of the characters in s. Text that is not
// UTF-8 counts as U+FFFD, so that one brings all bytes that can start no
// character.
func leadBytes(s *runeSet) byteSet {
	var out byteSet
	for _, r := range s.ranges {
		for c := r.lo; c <= r.hi; {
			var buf [utf8.UTFMax]byte
			n := utf8.EncodeRune(buf[:], c)
			out.add(buf[0])
			// Skip the characters that share this first byte.
			if shift := 6 * (n - 1); shift > 0 {
				c = c>>shift<<shift + 1<<shift
			} else {
				c++
			}
		}
	}
	if s.contains(utf8.RuneError) {
		for c := 0x80; c < 0x100; c++ {
			out.add(byte(c))
		}
	}
	return out
}

// firstBytes returns the bytes with which a match of n can start. If nullable is
// true it can also match without looking at a byte, or the answer is not known.
func firstBytes(n *node) (first byteSet, nullable bool) {
	switch n.kind {
	case nodeLit, nodeSet:
		return leadBytes(n.runes()), false
	case nodeGroup:
		return firstBytes(n.subs[0])
	case nodeRepeat:
		first, nullable = firstBytes(n.subs[0])
		return first, nullable || n.min == 0
	case nodeAlt:
		for _, sub := range n.subs {
			f, null := firstBytes(sub)
			first, nullable = first.union(f), nullable || null
		}
		return first, nullable
	case nodeCat:
		all := ^uint64(0)
		allowed := byteSet{all, all, all, all}
		ahead := false
		for _, sub := range n.subs {
			if sub.kind == nodeLook && !sub.behind && !sub.neg && first == (byteSet{}) {
				// Nothing is consumed yet: what follows must also match this.
				if f, null := firstBytes(sub.subs[0]); !null {
					allowed, ahead = allowed.intersection(f), true
				}
				continue
			}
			f, null := firstBytes(sub)
			if first = first.union(f); !null {
				return first.intersection(allowed), false
			}
		}
		if ahead && first == (byteSet{}) {
			return allowed, false
		}
		return first, true
	case nodeLook:
		if !n.behind && !n.neg {
			return firstBytes(n.subs[0])
		}
	}
	return first, true
}

// neededBytes returns bytes of which every text that matches n has at least one.
// It picks the rarest.
func neededBytes(n *node) (need byteSet, ok bool) {
	switch n.kind {
	case nodeLit, nodeSet:
		return leadBytes(n.runes()), true
	case nodeGroup:
		return neededBytes(n.subs[0])
	case nodeLook:
		if !n.neg {
			return neededBytes(n.subs[0])
		}
	case nodeRepeat:
		if n.min > 0 {
			return neededBytes(n.subs[0])
		}
	case nodeCat:
		for _, sub := range n.subs {
			if b, found := neededBytes(sub); found && (!ok || b.weight() < need.weight()) {
				need, ok = b, true
			}
		}
		return need, ok
	case nodeAlt:
		for _, sub := range n.subs {
			b, found := neededBytes(sub)
			if !found {
				return need, false
			}
			need = need.union(b)
		}
		return need, true
	}
	return need, false
}

// weight guesses how often ordinary text has a byte of b.
func (b *byteSet) weight() int {
	n := 0
	for c := range 256 {
		switch {
		case !b.contains(byte(c)):
		case c == ' ':
			n += 50
		case c >= 'a' && c <= 'z', c >= 0x80:
			n += 10
		case c >= '0' && c <= '9':
			n += 2
		default:
			n++
		}
	}
	return n
}

type compiler struct {
	prog  []inst
	memo  bool // remember loops that failed
	loops int
	err   error
}

func (c *compiler) fail(msg string) {
	if c.err == nil {
		c.err = errors.New(msg)
	}
}

func (c *compiler) emit(in inst) int {
	if len(c.prog) >= maxProgram {
		c.fail("too large")
		return 0
	}
	c.prog = append(c.prog, in)
	return len(c.prog) - 1
}

// loop returns the number of a new loop whose failures are remembered, or -1.
func (c *compiler) loop() int {
	if !c.memo {
		return -1
	}
	c.loops++
	return c.loops - 1
}

// node writes the program of n. Instructions go on with the next one unless they
// say otherwise, so the program of n goes on with what is written after it.
func (c *compiler) node(n *node) {
	if c.err != nil {
		return
	}
	switch n.kind {
	case nodeLit:
		c.emit(inst{op: opLit, lit: string(n.r)})
	case nodeSet:
		c.emit(inst{op: opSet, set: n.set})
	case nodeCat:
		c.cat(n.subs)
	case nodeAlt:
		c.alt(n.subs)
	case nodeRepeat:
		c.repeat(n)
	case nodeGroup:
		c.emit(inst{op: opSave, n: 2 * n.n})
		c.node(n.subs[0])
		c.emit(inst{op: opSave, n: 2*n.n + 1})
	case nodeAssert:
		c.emit(inst{op: n.op})
	case nodeRef:
		c.emit(inst{op: opRef, n: 2 * n.n})
	case nodeLook:
		c.look(n)
	}
}

func (c *compiler) cat(subs []*node) {
	for len(subs) > 0 {
		var lit []rune
		for len(subs) > 0 && subs[0].kind == nodeLit {
			lit = append(lit, subs[0].r)
			subs = subs[1:]
		}
		if lit != nil {
			c.emit(inst{op: opLit, lit: string(lit)})
			continue
		}
		c.node(subs[0])
		subs = subs[1:]
	}
}

func (c *compiler) alt(subs []*node) {
	pc := c.emit(inst{op: opAlt})
	if c.err != nil {
		return
	}
	table := &altTable{}
	// Alternatives that can start with the same bytes share a list.
	lists := map[string]uint16{}
	var starts []int
	var first []byteSet
	var ends []int
	for _, sub := range subs {
		f, nullable := firstBytes(sub)
		if nullable {
			f = byteSet{^uint64(0), ^uint64(0), ^uint64(0), ^uint64(0)}
			table.atEnd = append(table.atEnd, len(c.prog))
		}
		starts, first = append(starts, len(c.prog)), append(first, f)
		c.node(sub)
		ends = append(ends, c.emit(inst{op: opJump}))
	}
	for b := range 256 {
		var key strings.Builder
		var list []int
		for i, f := range first {
			if f.contains(byte(b)) {
				list = append(list, starts[i])
				key.WriteString(strconv.Itoa(i) + " ")
			}
		}
		n, ok := lists[key.String()]
		if !ok {
			n = uint16(len(table.lists))
			lists[key.String()] = n
			table.lists = append(table.lists, list)
		}
		table.byByte[b] = n
	}
	c.prog[pc].alts = table
	for _, e := range ends {
		c.prog[e].n = len(c.prog)
	}
}

func (c *compiler) repeat(n *node) {
	sub := n.subs[0]
	if sub.kind == nodeLit || sub.kind == nodeSet {
		in := inst{op: opRun, set: sub.runes(), min: n.min, max: n.max, lazy: n.lazy, loop: -1}
		if n.max < 0 {
			in.loop = c.loop()
		}
		c.emit(in)
		return
	}
	for range n.min {
		c.node(sub)
	}
	if n.max < 0 {
		pc := c.emit(inst{op: opSplit, lazy: n.lazy, loop: c.loop()})
		c.node(sub)
		c.emit(inst{op: opJump, n: pc})
		c.prog[pc].n = len(c.prog)
		return
	}
	var splits []int
	for range n.max - n.min {
		if c.err != nil {
			return
		}
		splits = append(splits, c.emit(inst{op: opSplit, lazy: n.lazy, loop: -1}))
		c.node(sub)
	}
	for _, pc := range splits {
		c.prog[pc].n = len(c.prog)
	}
}

func (c *compiler) look(n *node) {
	sub := n.subs[0]
	if sub.kind == nodeSet || sub.kind == nodeLit {
		c.emit(inst{op: opPeek, set: sub.runes(), behind: n.behind, neg: n.neg})
		return
	}
	if !n.behind {
		c.lookBody(sub, n, 0)
		return
	}
	// The length of what a look-behind matches must be known, so alternatives of
	// several lengths are looked for one by one.
	if size, ok := length(sub); ok {
		c.lookBody(sub, n, size)
		return
	}
	if sub.kind != nodeAlt {
		c.fail("look-behind without a fixed length")
		return
	}
	one := make([]*node, len(sub.subs))
	for i, alt := range sub.subs {
		if _, ok := length(alt); !ok {
			c.fail("look-behind without a fixed length")
			return
		}
		one[i] = &node{kind: nodeLook, behind: true, neg: n.neg, subs: []*node{alt}}
	}
	if n.neg {
		c.cat(one)
	} else {
		c.alt(one)
	}
}

func (c *compiler) lookBody(sub, n *node, back int) {
	pc := c.emit(inst{op: opLook, behind: n.behind, neg: n.neg, back: back})
	from := c.loops
	c.node(sub)
	c.emit(inst{op: opMatch})
	if c.err == nil {
		in := &c.prog[pc]
		in.n, in.loopsFrom, in.loopsTo = len(c.prog), from, c.loops
	}
}

// length returns how many characters n matches, if that is always the same.
func length(n *node) (size int, ok bool) {
	switch n.kind {
	case nodeEmpty, nodeAssert, nodeLook:
		return 0, true
	case nodeLit, nodeSet:
		return 1, true
	case nodeGroup:
		return length(n.subs[0])
	case nodeRepeat:
		size, ok = length(n.subs[0])
		return size * n.min, ok && n.min == n.max
	case nodeCat, nodeAlt:
		for i, sub := range n.subs {
			l, ok := length(sub)
			if !ok || n.kind == nodeAlt && i > 0 && l != size {
				return 0, false
			}
			if n.kind == nodeAlt {
				size = l
			} else {
				size += l
			}
		}
		return size, true
	}
	return 0, false
}
