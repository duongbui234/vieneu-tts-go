package g2p

import (
	"bufio"
	"fmt"
	"hash/fnv"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"unicode"
)

// matchesOf returns the matches in text, with [..] around the parts of text that
// match.
func matchesOf(pattern, text string) string {
	return mustCompile(pattern).replaceAllFunc(text, func(c *captures) string { return "[" + c.text(0) + "]" })
}

func TestUnicodeWordBoundaryAndLookaroundHelpers(t *testing.T) {
	for _, tc := range []struct{ name, pattern, text, want string }{
		{"word boundary after a tone", `\bẩm\b`, "độ ẩm 80, ẩmẩm", "độ [ẩm] 80, ẩmẩm"},
		{"superscript is no word rune", `\dm\b`, "50m² 50m2 50mm", "5[0m]² 50m2 50mm"},
		{"fraction is no word rune", `\b1\b`, "1½ 11 1", "[1]½ 11 [1]"},
		{"combining marks are", `\ba\b`, "a a\u0301 a\u200db a.", "[a] a\u0301 a\u200db [a]."},
		{"letter numbers and connectors are", `\w+`, "Ⅳ_‿x·y ²", "[Ⅳ_‿x]·[y] ²"},
		{"Ⓐ is", `\w`, "Ⓐ①", "[Ⓐ]①"},
		{"digits of every script", `\d+`, "12٣४ ½", "[12٣४] ½"},
		{"spaces", `\s+`, "a\u00a0\u3000\u0085b\u200bc", "a[\u00a0\u3000\u0085]b\u200bc"},
		{"no boundary", `\Bă\B`, "să că ăă cắăt", "să că ăă cắ[ă]t"},

		{"double âm", `(?i)\bâm\s+âm\s+(\S+)`, "Âm âm 5", "[Âm âm 5]"},
		{"factorial", `(?<=[0-9A-Za-z)])!`, "(a+b)! 3! ! đ!", "(a+b)[!] 3[!] ! đ!"},
		{"district", `\bQ\.\s*(?=\d|\p{Lu}\p{Ll})`, "Q. 1, Q.Bình, Q.B, IQ. 2", "[Q. ]1, [Q.]Bình, Q.B, IQ. 2"},
		{"date", `(?<![a-zA-Z\d])(?<![a-zA-Z\d][.,])(\d{1,2})(\/|-|\.){1}(\d{1,2})(\/|-|\.){1}(\d{4})(?!\d|[.,]\d)`,
			"10/02/2026 1.10/02/2026 10/02/2026.5 (1-2-2026)", "[10/02/2026] 1.10/02/2026 10/02/2026.5 ([1-2-2026])"},
		{"negative percent", `(?<![\d.,])[-–—]\s?(\d+(?:[.,]\d+)?)\s*%`, "-5% 3-5% – 1,5 %", "[-5%] 3-5% [– 1,5 %]"},
		{"adjacent", `(?<=\s)[-–](?=\s)`, " - - – -", " [-] [-] [–] -"},
		{"overlapping context", `(?<=\d),(?=\d)`, "1,2,3,,4", "1[,]2[,]3,,4"},
		{"look-behind with alternatives", `(?<=\d|[a-c]{2})x`, "1x abx ax xx", "1[x] ab[x] ax xx"},
		{"negative one", `(?<!\d|[a-c]{2})x`, "1x abx ax xx", "1x abx a[x] [x][x]"},
		{"back-reference", `([./])\d\1`, "1.2.3 1/2.3", "1[.2.]3 1/2.3"},
		{"look-ahead with a back-reference", `(\d(kg|g))-(?=\d\2)`, "1kg-2kg 1kg-2g", "[1kg-]2kg 1kg-2g"},

		{"folding of s and k", `(?i)sk`, "SK ſ\u212a sK şk", "[SK] [ſ\u212a] [sK] şk"},
		{"folding of a class", `(?i)[^a-zà]+`, "aÀ\u212a1É", "aÀ\u212a[1É]"},
		{"folding of ß, not of İ", `(?i)ßi`, "ẞI ẞİ ssi", "[ẞI] ẞİ ssi"},
		{"folding of a large set", `(?i)\p{Ll}+`, "ẞĐđ1", "[ẞĐđ]1"},
		{"folding ends with the group", `(?i:a)b`, "Ab AB", "[Ab] AB"},
		{"first alternative", `a|ab`, "ab", "[a]b"},
		{"back to another alternative", `(?:a|ab)c`, "abc ac", "[abc] [ac]"},
		{"lazy", `<.*?>`, "<a><b>\n<\n>", "[<a>][<b>]\n<\n>"},
		{"lazy and dot for all", `(?s)<.*?>`, "<\n>>", "[<\n>]>"},
		{"counts", `\ba{2,3}?b*`, "a aa aaa aab", "a [aa] [aa]a [aab]"},
		{"lines", `(?m)^-$`, "-\n-\n --", "[-]\n[-]\n --"},
		{"text", `^-|-$`, "--\n--", "[-]-\n-[-]"},
		{"empty matches", `(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])`, "fooBarXMLFile", "foo[]Bar[]XML[]File"},
		{"no empty match after another", `a*`, "baac", "[]b[aa]c[]"},
		{"empty match that hides an alternative", `a*|b`, "ab", "[a]b[]"},
		{"look-ahead over the same letters again", `\w(?=\w*1)`, "aaa1a", "[a][a][a]1a"},
		// The memory of failed loops has 64 places in a word.
		{"look-ahead over many letters again", `a(?=a*b)`, strings.Repeat("a", 200) + "b", strings.Repeat("[a]", 200) + "b"},
		{"look-ahead in a look-ahead", `\w(?=(?:\w(?=\w*b))+)`, strings.Repeat("a", 200) + "b", strings.Repeat("[a]", 199) + "ab"},
		// Here the loop ends in the word after the one where the look-behind starts.
		{"look-behind in a look-ahead", `a(?=a*(?<=aa)b)`, strings.Repeat("a", 192) + "b", strings.Repeat("[a]", 192) + "b"},
		{"loops over words in a look-ahead", `\b\w(?=(?:\w+ )*\w+!)`, strings.Repeat("ab ", 80) + "ab!", strings.Repeat("[a]b ", 80) + "[a]b!"},
		{"lazy loop in a look-ahead", `a(?=\w*?b)`, strings.Repeat("a", 200) + "b", strings.Repeat("[a]", 200) + "b"},
		{"look-ahead after something optional", `\s*(?=x)\w`, "  xy", "[  x]y"},
		{"verbose", "(?ix)\n a\\ b # comment\n [ #]c", "AB c a b#C", "AB c [a b#C]"},
		{"escapes", `[\u1eb1\xA0\u{2026}\x22\-]+`, "ằ…\u00a0\"-x", "[ằ…\u00a0\"-]x"},
		{"categories", `\p{Lu}\p{Ll}\P{L}`, "Đã, đÃ, ĐÃ", "[Đã,] đÃ, ĐÃ"},
	} {
		if got := matchesOf(tc.pattern, tc.text); got != tc.want {
			t.Errorf("%s: %q, want %q", tc.name, got, tc.want)
		}
	}
}

func TestReplace(t *testing.T) {
	for _, tc := range []struct{ pattern, text, template, want string }{
		{`(\d)m²`, "1m² 2m²", "${1}2", "12 22"},
		{`(\d)-(\d)`, "1-2, 3-4", "$1 đến $2%", "1 đến 2%, 3 đến 4%"},
		{`(a)|(b)`, "ab", "<$1,$2>", "<a,><,b>"},
		{`a`, "a", "$$1 $0", "$1 a"},
		{`x`, "abc", "y", "abc"},
		{``, "đ1", "-", "-đ-1-"},
	} {
		if got := mustCompile(tc.pattern).replaceAll(tc.text, tc.template); got != tc.want {
			t.Errorf("%s in %q: %q, want %q", tc.pattern, tc.text, got, tc.want)
		}
	}
	if got := mustCompile(`\d`).replaceFirst("a1b2", "<$0>"); got != "a<1>b2" {
		t.Errorf("first only: %q", got)
	}
	// Rust would put nothing in place of these.
	for _, template := range []string{"$1a", "$1_", "$1đến", "$3", "${1", "${x}", "$", "$ 1"} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("template %q is accepted", template)
				}
			}()
			if got := mustCompile(`(a)(b)`).replaceAll("ab", template); got != "" {
				t.Errorf("template %q gives %q", template, got)
			}
		}()
	}
}

func TestCaptures(t *testing.T) {
	re := mustCompile(`(?P<neg>-)?(\d+)(?=(k)?)`)
	var got []string
	out := re.replaceAllFunc("x-12k 5đ", func(c *captures) string {
		_, neg := c.group(1)
		got = append(got, fmt.Sprint(c.before(), "|", c.text(0), "|", c.after(), "|", neg, c.start(1), c.end(2), "|", c.text(3)))
		// The same pattern can be used in here.
		return re.replaceAllFunc(c.text(0), func(c *captures) string { return "<" + c.text(2) + ">" })
	})
	if want := []string{"x|-12|k 5đ|true 1 4|k", "x-12k |5|đ|false -1 7|"}; !slices.Equal(got, want) {
		t.Errorf("%q, want %q", got, want)
	}
	if out != "x<12>k <5>đ" {
		t.Errorf("%q", out)
	}
	// What a look-ahead captured does not count in another alternative.
	mustCompile(`(?:(?=(a))ab|a(c))`).each("ac", func(c *captures) bool {
		if text, ok := c.group(1); ok || text != "" || c.start(1) != -1 || c.text(2) != "c" {
			t.Errorf("captures %v", c.loc)
		}
		return true
	})
	if got := re.findAll("-1 2"); !slices.Equal(got, []string{"-1", "2"}) {
		t.Errorf("all: %q", got)
	}
	if from, to, ok := re.find("đ 12"); from != 3 || to != 5 || !ok || !re.match("1") || re.match("-") {
		t.Errorf("find: %d %d %v", from, to, ok)
	}
}

// TestCompileErrors has syntax that upstream's patterns do not use. Some of it has
// another meaning in the crates, so it must not pass silently.
func TestCompileErrors(t *testing.T) {
	for _, pattern := range []string{
		`(`, `)`, `a)`, `(a`, `(?:a`, `(?=a`, `[a`, `[`, `[]a]`, `[a[b]]`, `[[:alpha:]]`, `[a&&b]`, `[a--b]`, `[a~~b]`, `[b-a]`, `[\d-a]`, `[a-\d]`, `[\b]`,
		`*a`, `a**`, `a*+`, `a+?+`, `a{2}{3}`, `^*`, `\b+`, `(?=a)*`, `()+`, `(a*)*`, `(?:a?|b)+`, `(?:\b)*`,
		`((?=a))+`, `(x|(?=a))+`, `(?:\b(?=a))+`, `(a)((?=a))+\1`, `(?:a|(?<=b)(?=c))*`, `(?:(?!a)b?)+`, `(a*)(?:\1)+`,
		`a{`, `{`, `a{x}`, `a{2,1}`, `a{,2}`, `a{1001}`, `a{-1}`, `a{2 }`, `(?:(?:a{1000}b){1000}c){1000}`,
		`\`, `\q`, `\A`, `\z`, `\Z`, `\K`, `\G`, `\h`, `\k<a>`, `\<`, `\b{start}`, `\0`, `\e`, `\đ`, `\ `, `[\1]`,
		`\1`, `(a\1)`, `\1(a)`, `(a)\2`, `\x`, `\x4`, `\xzz`, `\u{}`, `\u{110000}`, `\u{d800}`, `\u12`, `\u{41`, `\x{-1}`,
		`\p`, `\pL`, `\p{`, `\p{}`, `\p{^L}`, `\p{Greek}`, `\p{Cn}`, `\p{Foo}`, `\p}`,
		`(?`, `(?)`, `(?-)`, `(?i`, `(?-:a)`, `(?i-:a)`, `(?U)a`, `(?u)a`, `(?R)a`, `(?>a)`, `(?#a)`, `(?<a>b)`, `(?P=a)`, `(?P<>a)`, `(?P<1>a)`, `(?P<a`, `(?(1)a)`, `(?|a)`,
		`(?<=a+)`, `(?<!a|b*)`, `(?<=(?:a|bb)c)`, `(a)(?<=\1)`, "\xff",
	} {
		if re, err := compile(pattern); err == nil {
			t.Errorf("%q is accepted: %v", pattern, re.prog)
		} else if !strings.HasPrefix(err.Error(), "g2p: pattern ") {
			t.Errorf("%q: %v", pattern, err)
		}
	}
}

// golden is testdata/regex_golden.tsv, what the Rust crates find.
type golden struct {
	names, patterns, texts []string
	lines                  []string // M and H
}

var goldenPatterns = sync.OnceValues(func() (*golden, error) {
	g := &golden{}
	f, err := os.Open(filepath.Join("testdata", "regex_golden.tsv"))
	if err != nil {
		return nil, err
	}
	defer f.Close()
	unescape := strings.NewReplacer(`\\`, `\`, `\n`, "\n", `\r`, "\r", `\t`, "\t")
	lines := bufio.NewScanner(f)
	for lines.Scan() {
		line := lines.Text()
		switch f := strings.Split(line, "\t"); f[0] {
		case "P":
			g.names = append(g.names, f[2])
			g.patterns = append(g.patterns, unescape.Replace(f[3]))
		case "T":
			g.texts = append(g.texts, unescape.Replace(f[1]))
		default:
			g.lines = append(g.lines, line)
		}
	}
	return g, lines.Err()
})

func readGolden(t testing.TB) *golden {
	t.Helper()
	g, err := goldenPatterns()
	if err != nil {
		t.Fatal(err)
	}
	if len(g.patterns) < 200 || len(g.texts) < 400 || len(g.lines) < 1000 {
		t.Fatalf("%d patterns, %d texts, %d lines", len(g.patterns), len(g.texts), len(g.lines))
	}
	return g
}

// TestRegexGolden compares all matches and captures of every pattern of sea-g2p
// with those of the crates regex and fancy-regex.
func TestRegexGolden(t *testing.T) {
	g := readGolden(t)
	var got []string
	for p, pattern := range g.patterns {
		re := mustCompile(pattern)
		hash, shown := fnv.New64a(), 0
		for n, text := range g.texts {
			var line []byte
			re.each(text, func(c *captures) bool {
				if line == nil {
					line = fmt.Appendf(nil, "M\t%d\t%d\t", p, n)
				} else {
					line = append(line, ';')
				}
				for i, v := range c.loc {
					if i > 0 {
						line = append(line, ',')
					}
					line = strconv.AppendInt(line, int64(v), 10)
				}
				return true
			})
			if line == nil {
				continue
			}
			if shown++; shown <= 5 {
				got = append(got, string(line))
			}
			hash.Write(append(line, '\n'))
		}
		got = append(got, fmt.Sprintf("H\t%d\t%016x", p, hash.Sum64()))
	}
	for i := range max(len(got), len(g.lines)) {
		if i < min(len(got), len(g.lines)) && got[i] == g.lines[i] {
			continue
		}
		if i >= min(len(got), len(g.lines)) {
			t.Fatalf("%d lines, want %d", len(got), len(g.lines))
		}
		f := strings.Split(g.lines[i], "\t")
		p, _ := strconv.Atoi(f[1])
		t.Errorf("%s %s\n got %s\nwant %s", g.names[p], g.patterns[p], got[i], g.lines[i])
		if f[0] == "M" {
			n, _ := strconv.Atoi(f[2])
			t.Fatalf("text %q", g.texts[n])
		}
		t.Fatal("the hash of all matches; `cargo run` testdata/golden.rs without its limit to see which one")
	}
}

// TestDamagedPatternsAndTexts has nothing to compare with: it looks for panics.
func TestDamagedPatternsAndTexts(t *testing.T) {
	g := readGolden(t)
	for _, pattern := range g.patterns {
		for i := range min(len(pattern), 100) {
			compile(pattern[:i])
			compile(pattern[i:])
		}
	}
	rng := rand.New(rand.NewPCG(1, 2))
	var texts []string
	for range 30 {
		b := []byte(strings.Join([]string{g.texts[rng.IntN(len(g.texts))], g.texts[rng.IntN(len(g.texts))]}, ""))
		for i := range b {
			if rng.IntN(4) == 0 {
				b[i] = byte(rng.Uint32())
			}
		}
		texts = append(texts, string(b))
	}
	for _, pattern := range g.patterns {
		re := mustCompile(pattern)
		for _, text := range texts {
			re.each(text, func(c *captures) bool {
				c.text(0)
				return true
			})
		}
	}
}

// TestLinearTime counts how often a search turns back. Without the memory of
// failed loops these take more than the age of the universe.
func TestLinearTime(t *testing.T) {
	for _, tc := range []struct{ pattern, unit string }{
		{`(?:a+)+b`, "a"},
		{`(?:a|a)+b`, "a"},
		{`(?:a+?)+?b`, "a"},
		{`(\w+\s?)+!`, "đi "},
		{`(?:(?:a+,?)+;?)+b`, "a,"},
		{`\d+(?:[.,]\d+)*(?:[.,]\d+)*x`, "1."},
		{`(?=(?:a+)+b)a`, "a"},
		{`x(?:\d{1,15}-?)+y`, "1"},
	} {
		re := mustCompile(tc.pattern)
		n := 10_000
		m := new(matcher)
		m.reset(re, "x"+strings.Repeat(tc.unit, n))
		if m.search(0) {
			t.Errorf("%s matches", tc.pattern)
		}
		if m.steps > 20*len(m.src) {
			t.Errorf("%s: turned back %d times for %d bytes", tc.pattern, m.steps, len(m.src))
		}
	}
}

func TestBackReferenceGivesUp(t *testing.T) {
	// 2^60 ways to split the letters.
	hard := "b" + strings.Repeat("a", 60)
	re := mustCompile(`(b)(?:a+)+\1`)
	if got := re.findAll("bab " + hard + " bab"); !slices.Equal(got, []string{"bab"}) {
		t.Errorf("%q, want only the match before the hard part", got)
	}
	if mustCompile(`(b)(?!(?:a+)+\1)`).match(hard) {
		t.Error("gave up in a negative look-ahead, and that counts as a match")
	}
}

// TestStepsStartAgain has texts that together take more than maxSteps, but none of
// the searches from one match to the next does.
func TestStepsStartAgain(t *testing.T) {
	const n = 20
	part := "b" + strings.Repeat("a", 16) + " bab " // 2^16 ways
	re := mustCompile(`(b)(?:a+)+\1`)
	m := new(matcher)
	m.reset(re, part)
	if !m.search(0) || m.steps*n < maxSteps {
		t.Errorf("one part takes %d steps", m.steps)
	}
	if got := len(re.findAll(strings.Repeat(part, n))); got != n {
		t.Errorf("%d matches, want %d", got, n)
	}
}

func TestRegexConcurrentUse(t *testing.T) {
	g := readGolden(t)
	re := mustCompile(g.patterns[slices.Index(g.names, "RE_TECHNICAL")])
	all := strings.Join(g.texts, " ")
	want := re.findAll(all)
	if len(want) < 20 {
		t.Fatalf("%d matches", len(want))
	}
	var wg sync.WaitGroup
	for range 4 {
		wg.Go(func() {
			for range 5 {
				if got := re.findAll(all); !slices.Equal(got, want) {
					t.Errorf("%d matches, want %d", len(got), len(want))
				}
			}
		})
	}
	wg.Wait()
}

func TestQuoteMeta(t *testing.T) {
	const s = `a.b*c+d?(e)|[f]{2}^$\#&-~ đ/_`
	if re := mustCompile(quoteMeta(s)); re.replaceAll("<"+s+">", "") != "<>" {
		t.Errorf("%s does not match itself", quoteMeta(s))
	}
}

func TestRustStrings(t *testing.T) {
	for _, tc := range []struct{ in, lower, upper string }{
		{"Đường ẨM K\u212a", "đường ẩm kk", "ĐƯỜNG ẨM K\u212a"},
		{"Straße ﬁ ŉ", "straße ﬁ ŉ", "STRASSE FI ʼN"},
		{"İI ı", "i̇i ı", "İI I"},
		{"ΟΔΟΣ Σ ΑΣ. ΑΣ.Α ΣΑ Α'Σ", "οδος σ ας. ασ.α σα α'ς", "ΟΔΟΣ Σ ΑΣ. ΑΣ.Α ΣΑ Α'Σ"},
		{"ǅ", "ǆ", "Ǆ"},
		{"", "", ""},
	} {
		if got := toLower(tc.in); got != tc.lower {
			t.Errorf("lower case of %q: %q, want %q", tc.in, got, tc.lower)
		}
		if got := toUpper(tc.in); got != tc.upper {
			t.Errorf("upper case of %q: %q, want %q", tc.in, got, tc.upper)
		}
	}
	for _, tc := range []struct {
		name string
		f    func(rune) bool
		yes  string
		no   string
	}{
		{"word", isWordRune, "aĐế_‿9٣Ⅳ\u0301\u200dªⓐ的", "²½①- \u200b€·"},
		{"alphabetic", isAlphabetic, "aĐế\u0345Ⅳªⓐ的", "9_²\u0301\u200d-"},
		{"alphanumeric", isAlphanumeric, "aĐ9²½①٣Ⅳ的", "_\u0301- €"},
		{"upper", isUpper, "AĐẾⅣⒶ", "aª的1ǅ"},
		{"lower", isLower, "ađếªⅳⓐ", "A的1ǅ"},
	} {
		for _, r := range tc.yes {
			if !tc.f(r) {
				t.Errorf("%s: no for %q", tc.name, r)
			}
		}
		for _, r := range tc.no {
			if tc.f(r) {
				t.Errorf("%s: yes for %q", tc.name, r)
			}
		}
	}
	// So strings.Fields and strings.TrimSpace are split_whitespace and trim.
	for r := range rune(0x10000) {
		if unicode.IsSpace(r) != unicode.Is(unicode.White_Space, r) {
			t.Errorf("unicode.IsSpace(%U) is not White_Space", r)
		}
	}
}

// plainSentence has 250 characters.
const plainSentence = "Ngày 15/3/2026, công ty ABC công bố doanh thu quý I đạt 125.000 tỷ đồng, tăng 5,5% so với cùng kỳ năm trước; giá cổ phiếu hiện ở mức 45.300đ trên sàn HOSE, và ông Nguyễn Văn An cho biết nhóm sẽ chạy model trên CPU và API mới trong khoảng 10-12 tuần."

func benchmarkRegex(b *testing.B, name string, matches int) {
	g := readGolden(b)
	re := mustCompile(g.patterns[slices.Index(g.names, name)])
	if got := len(re.findAll(plainSentence)); got != matches {
		b.Fatalf("%d matches, want %d", got, matches)
	}
	b.ReportAllocs()
	for b.Loop() {
		re.each(plainSentence, func(*captures) bool { return true })
	}
}

func BenchmarkRegexNoMatch(b *testing.B) { benchmarkRegex(b, "RE_RANGE_SAME_UNIT", 0) }
func BenchmarkRegexMatch(b *testing.B)   { benchmarkRegex(b, "RE_NUMBER", 8) }

// BenchmarkRegexAll looks for every pattern of sea-g2p.
func BenchmarkRegexAll(b *testing.B) {
	g := readGolden(b)
	var all []*regex
	for i, pattern := range g.patterns {
		if g.names[i] != "random" {
			all = append(all, mustCompile(pattern))
		}
	}
	b.ReportAllocs()
	for b.Loop() {
		for _, re := range all {
			re.each(plainSentence, func(*captures) bool { return true })
		}
	}
}

func BenchmarkCompileAll(b *testing.B) {
	g := readGolden(b)
	for b.Loop() {
		for i, pattern := range g.patterns {
			if g.names[i] != "random" {
				mustCompile(pattern)
			}
		}
	}
}
