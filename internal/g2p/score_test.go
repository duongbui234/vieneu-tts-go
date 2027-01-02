package g2p

import (
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// The files in testdata/score say how a text should be read, in the words that a person
// would say:
//
//	[a|b]   a choice, and [a|] words that may be left out
//	{link}  a word to be read in English; a letter in braces has its name in either language
//
// judge holds a normalized text against that.

// A wanted word, or a letter if it is English and no longer than that.
type wanted struct {
	text    string
	english bool
}

// judge tells whether got, a normalized text, has the words of want, and whether G2P with
// the dictionary d would also read each in the right language. Spellings and ways to say
// a number that are equally right count as the same.
func judge(want, got string, d *Dict) (words, language bool) {
	j := jury{said: saidWords(got, d), d: d}
	places := parseWant(want)
	words = j.hears(places)
	j.language = true
	return words, j.hears(places)
}

// saidWords returns the words that G2P makes of a normalized text, in the common form of
// alike. Those read in English end in "^", and those that only look Vietnamese and that
// G2P has to cut end in "?". A word in <en> that the dictionary has only in Vietnamese is
// read in that.
func saidWords(normalized string, d *Dict) []string {
	tokens := d.tokens(straightQuotes.Replace(normalized))
	chooseLanguages(tokens)
	var words []string
	for _, t := range tokens {
		word := toLower(t.text)
		phonemes, merged := d.LookupMerged(word)
		switch {
		case t.lang == noLanguage:
		case t.lang == english && (!merged || strings.Contains(phonemes, "<en>")):
			words = append(words, word+"^")
		case !t.known:
			words = append(words, word+"?")
		default:
			words = append(words, word)
		}
	}
	return alike(words)
}

// parseWant returns the choices for each place of a text, each a run of words.
func parseWant(want string) [][][]wanted {
	var places [][][]wanted
	for want != "" {
		part, rest := want, ""
		if i := strings.IndexByte(want, '['); i > 0 {
			part, rest = want[:i], want[i:]
		} else if i == 0 {
			part, rest, _ = strings.Cut(want[1:], "]")
		}
		var choices [][]wanted
		for _, choice := range strings.Split(part, "|") {
			choices = append(choices, parseRun(choice))
		}
		places, want = append(places, choices), rest
	}
	return places
}

func parseRun(text string) []wanted {
	var run []wanted
	for i, part := range strings.Split(strings.ReplaceAll(text, "}", "{"), "{") {
		words := strings.FieldsFunc(toLower(nfc(part)), func(r rune) bool { return r != '\'' && !isWordRune(r) })
		if i%2 == 0 {
			words = alike(words)
		}
		for _, word := range words {
			run = append(run, wanted{word, i%2 == 1})
		}
	}
	return run
}

// alike turns what can be said or written in more than one way into one of them.
func alike(words []string) []string {
	words = slices.Clone(words)
	for i, word := range words {
		words[i] = alikeWord(word)
	}
	for _, same := range sayings {
		from, to := strings.Fields(same[0]), strings.Fields(same[1])
		for i := 0; i+len(from) <= len(words); i++ {
			if i+len(from) < len(words) && words[i+len(from)] == "mươi" {
				continue // "ba mươi bốn mươi" are two numbers
			}
			if slices.Equal(words[i:i+len(from)], from) {
				words = slices.Replace(words, i, i+len(from), to...)
			}
		}
	}
	return words
}

var sayings = [][2]string{
	{"ngàn", "nghìn"}, {"linh", "lẻ"}, {"mươi bốn", "mươi tư"}, {"tháng bốn", "tháng tư"},
	{"nghìn không trăm", "nghìn"}, // 2026: "hai nghìn hai mươi sáu" is said, too
	{"đô la mĩ", "đô la"}, {"euro^", "euro"}, {"ơ rô", "euro"},
	{"xăng ti", "xen ti"}, {"hẹc", "héc"}, {"kí lô", "ki lô"}, {"ki lô gram", "ki lô gam"},
}

// alikeWord puts the tone where the old spelling has it ("hòa", not "hoà") and writes a
// final y with a tone as i ("quí", not "quý").
func alikeWord(word string) string {
	for _, pair := range []string{"oa", "oe", "uy"} {
		for _, tone := range []string{"\u0300", "\u0301", "\u0303", "\u0309", "\u0323"} {
			if start, ok := strings.CutSuffix(word, nfc(pair+tone)); ok && start != "q" {
				return start + nfc(pair[:1]+tone+pair[1:])
			}
		}
	}
	for _, tone := range []string{"\u0300", "\u0301", "\u0303", "\u0309", "\u0323"} {
		if start, ok := strings.CutSuffix(word, nfc("y"+tone)); ok && (start == "th" || start == "qu" || len([]rune(start)) <= 1 && !strings.ContainsAny(start, vowels)) {
			return start + nfc("i"+tone)
		}
	}
	return word
}

// lettersAreCalled has the names of letters that people use, in either language. Those
// of English are for when the normalizer writes them as Vietnamese would.
var lettersAreCalled = map[string]string{
	"a": "a|ây", "b": "bê|bờ", "c": "xê|cờ|cê", "d": "đê", "đ": "đê", "e": "e|ê", "f": "ép|ép phờ",
	"g": "gờ|giê|gê", "h": "hát", "i": "i", "j": "giây|gi", "k": "ca", "l": "lờ|e lờ", "m": "mờ|em|em mờ",
	"n": "nờ|en|en nờ", "o": "ô|o", "p": "pê|phê", "q": "quy|qui|cu", "r": "rờ|e rờ", "s": "ét|ét xì|ét sì",
	"t": "tê", "u": "u", "v": "vê", "w": "vê kép|đắp liu", "x": "ích|ích xì", "y": "y|i dài", "z": "dét|giét",
}

// A jury listens to the words that were said.
type jury struct {
	said     []string
	d        *Dict
	language bool // whether the language of each word matters
}

func (j jury) hears(places [][][]wanted) bool {
	at := []int{0} // where in said the next place can begin
	for _, choices := range places {
		var next []int
		for _, from := range at {
			for _, run := range choices {
				next = append(next, j.ends(run, from)...)
			}
		}
		slices.Sort(next)
		at = slices.Compact(next)
	}
	return slices.Contains(at, len(j.said))
}

// ends returns where run can end if it begins at from.
func (j jury) ends(run []wanted, from int) []int {
	if len(run) == 0 {
		return []int{from}
	}
	if from == len(j.said) {
		return nil
	}
	var out []int
	want := run[0]
	if want.english {
		// "youtube" may be said as "you tube", and "email" as "e mail", but not letter by
		// letter.
		for to, parts, letters := from, "", 0; to < len(j.said) && len(parts) < len(want.text) && j.isIn(english, to); to++ {
			part := strings.TrimSuffix(j.said[to], "^")
			if parts += part; len(part) == 1 {
				letters++
			}
			if parts == want.text && letters < 2 {
				out = append(out, j.ends(run[1:], to+1)...)
			}
		}
		for _, name := range strings.Split(lettersAreCalled[want.text], "|") {
			if words := strings.Fields(name); len(words) > 0 && j.saysAt(words, from) {
				out = append(out, j.ends(run[1:], from+len(words))...)
			}
		}
	} else if j.saysAt([]string{want.text}, from) {
		out = j.ends(run[1:], from+1)
	}
	// "xinchào" stands for "xin chào" if it sounds like that.
	word, joined, sounds := strings.TrimRight(j.said[from], "^?"), "", []string(nil)
	lang := vietnamese
	if strings.HasSuffix(j.said[from], "^") {
		lang = english
	}
	for i, want := range run {
		if j.language && want.english != (lang == english) {
			break
		}
		joined += want.text
		sounds = append(sounds, j.sound(want.text, lang))
		if i > 0 && joined == word && j.sound(word, lang) == strings.Join(sounds, "") {
			out = append(out, j.ends(run[i+1:], from+1)...)
		}
		if len(joined) >= len(word) {
			break
		}
	}
	return out
}

// sound returns the phonemes of a word without spaces and stress.
func (j jury) sound(word string, lang language) string {
	phonemes, ok := j.d.lookup(word, lang)
	if !ok {
		phonemes = j.d.readUnknown(word, lang)
	}
	return strings.NewReplacer(" ", "", "ˈ", "", "ˌ", "").Replace(phonemes)
}

func (j jury) isIn(lang language, at int) bool {
	return !j.language || strings.HasSuffix(j.said[at], "^") == (lang == english)
}

// saysAt tells whether the Vietnamese words are said from at on.
func (j jury) saysAt(words []string, at int) bool {
	if at+len(words) > len(j.said) {
		return false
	}
	for i, word := range words {
		if !j.isIn(vietnamese, at+i) || strings.TrimSuffix(j.said[at+i], "^") != word {
			return false
		}
	}
	return true
}

func TestJudge(t *testing.T) {
	d := miniPipeline(t).dict
	for _, c := range []struct {
		want, got       string
		words, language bool
	}{
		{"[ngày|] ba tháng tư", "ngày ba tháng bốn", true, true},
		{"[ngày|] ba tháng tư", "ba tháng tư.", true, true},
		{"[ngày|] ba tháng tư", "ngày ba tháng năm", false, false},
		{"hai nghìn năm", "hai ngàn năm", true, true},
		{"hòa bình là tỉ số", "hoà bình là tỷ số", true, true},
		{"mở {link} này", "mở <en>link</en> này", true, true},
		{"mở {link} này", "mở lờ i nờ ca này", false, false},
		{"bật {cam} lên", "bật cam lên", true, false},
		{"bật cam lên", "bật <en>cam</en> lên", true, false},
		// Letters have more than one name, in either language.
		{"{u s b} này", "u ét bê này", true, true},
		{"{u s b} này", "<en>u s b</en> này", true, true},
		{"{u s b} này", "u ét xê này", false, false},
		// English may come in parts, and so may what G2P cuts itself.
		{"xem {youtube}", "xem <en>you tube</en>", true, true},
		{"xem {youtube}", "xem <en>you</en>", false, false},
		{"này hay", "này", false, false},
		{"này", "này hay", false, false},
		{"[{a b}|xin chào] bạn", "xin chào bạn", true, true},
		// What G2P cuts itself counts as it cuts it, letters that it spells among them.
		{"[kết quả|{k q x s}]", "kqxs", true, true},
		{"khúc khủyu", "khúc khủyu", false, false}, // it says "khủ y u"
		// A word that is spelled is not read, and a word is not always its letters.
		{"{email} này", "<en>e mail</en> này", true, true},
		{"{nasa} này", "<en>n a s a</en> này", false, false},
		{"{u s b} này", "<en>usb</en> này", true, true},
		{"{a i} đang hỏi", "<en>ai</en> đang hỏi", false, false}, // it says "ai", who
		{"{s t} này", "<en>st</en> này", false, false},           // it says "saint"
		// The dictionary has "tom" only in Vietnamese, and G2P takes that.
		{"{tom} này", "<en>tom</en> này", true, false},
		{"cỡ ba mươi [nhân|] bốn mươi", "cỡ ba mươi bốn mươi", true, true},
		{"việt nam đồng ý", "đồng ý", false, false},
		{"", "", true, true},
	} {
		if words, language := judge(c.want, c.got, d); words != c.words || language != c.language {
			t.Errorf("judge(%q, %q) = %v, %v, want %v, %v", c.want, c.got, words, language, c.words, c.language)
		}
	}
}

// behindNewest has the categories in which the newest sea-g2p is better than this package,
// and when that is to end. No other may be worse.
var behindNewest = map[string]string{
	"ratio": `it reads a score some words after "tỷ số", which is for the reader of scores`,
}

// onlyOwn has texts that the dictionary of this package is needed for: that of sea-g2p has
// no battery for "pin", but the English word.
var onlyOwn = map[string]bool{"Pin 5000mAh dùng cả ngày.": true, "Pin yếu rồi, sạc đi.": true}

// TestScorecard holds this package against sea-g2p v0.13.1 and the newest version, on
// texts for which a person has written down how they should be read. With
// VIENEU_TEST_G2P_UPDATE set, it notes in own.tsv which are read right now.
func TestScorecard(t *testing.T) {
	listed := readImprovements(t)
	check := func(t *testing.T, p *Pipeline, isOwn bool) []scoredText {
		texts := readScore(t)
		for i := range texts {
			c := &texts[i]
			c.was = c.was && (isOwn || !onlyOwn[c.text])
			c.normalized, c.phonemes = p.Normalize(c.text), p.Phonemize(c.text)
			_, c.ours = judge(c.want, c.normalized, p.dict)
			for _, complaint := range checkVerdicts(*c, p.dict) {
				t.Error(complaint)
			}
		}
		table, complaints := compareScores(texts, behindNewest, listed)
		t.Log(table)
		for _, complaint := range complaints {
			t.Error(complaint)
		}
		return texts
	}
	t.Run("own", func(t *testing.T) {
		texts := check(t, openPipeline(t, ""), true)
		if os.Getenv("VIENEU_TEST_G2P_UPDATE") != "" {
			noteRight(t, texts)
		}
	})
	t.Run("mini", func(t *testing.T) { check(t, miniPipeline(t), false) })
	t.Run("real", func(t *testing.T) { check(t, openPipeline(t, realDictPath(t)), false) })
}

// A scoredText is a text, how it should be read, and who reads all its words right and in
// the right language: a line of own.tsv. The columns for sea-g2p stay as they are when G2P
// changes here.
type scoredText struct {
	category, text, want string
	old, newest          bool // sea-g2p v0.13.1, and the newest
	was                  bool // this package, when own.tsv was last written

	sea                  [2]seaReading // v0.13.1, and the newest
	normalized, phonemes string        // by this package
	ours                 bool          // whether that is right
}

// A seaReading is what a version of sea-g2p makes of a text.
type seaReading struct{ normalized, phonemes string }

// newestSea is the commit of sea-g2p that is called the newest here, of 28 December 2026.
const newestSea = "2bc1c28"

// scoreTexts is how many texts own.tsv has at least, so that none gets lost.
const scoreTexts = 460

var scoreColumns = []string{"category", "text", "want", "v0.13.1", newestSea, "here"}

func readScore(t testing.TB) []scoredText {
	t.Helper()
	sea := map[string][2]seaReading{}
	for _, row := range readTable(t, filepath.Join("score", "sea.tsv"), "text", "v0.13.1", "its phonemes", newestSea, "its phonemes") {
		sea[row[0]] = [2]seaReading{{row[1], row[2]}, {row[3], row[4]}}
	}
	var texts []scoredText
	for _, row := range readTable(t, filepath.Join("score", "own.tsv"), scoreColumns...) {
		c := scoredText{category: row[0], text: row[1], want: row[2], old: row[3] == "+", newest: row[4] == "+", was: row[5] == "+"}
		for _, verdict := range row[3:] {
			if verdict != "+" && verdict != "-" {
				t.Fatalf("own.tsv: %q: %q is neither + nor -", c.text, verdict)
			}
		}
		if strings.Count(c.want, "[") != strings.Count(c.want, "]") || strings.Count(c.want, "{") != strings.Count(c.want, "}") {
			t.Fatalf("own.tsv: brackets without an end: %q", c.want)
		}
		said, ok := sea[c.text]
		if !ok {
			t.Fatalf("sea.tsv does not have %q: write it again with parity.py", c.text)
		}
		c.sea = said
		texts = append(texts, c)
	}
	if len(texts) < scoreTexts {
		t.Fatalf("own.tsv has %d texts, want %d", len(texts), scoreTexts)
	}
	return texts
}

// noteRight writes own.tsv again, with a + for each text that is read right now. It never
// takes one away.
func noteRight(t *testing.T, texts []scoredText) {
	t.Helper()
	verdict := map[bool]string{true: "+", false: "-"}
	lines := []string{strings.Join(scoreColumns, "\t")}
	for _, c := range texts {
		lines = append(lines, strings.Join([]string{c.category, c.text, c.want, verdict[c.old], verdict[c.newest], verdict[c.was || c.ours]}, "\t"))
	}
	if err := os.WriteFile(filepath.Join("testdata", "score", "own.tsv"), []byte(strings.Join(lines, "\n")+"\n"), 0o666); err != nil {
		t.Fatal(err)
	}
}

// checkVerdicts judges the two readings by sea-g2p again and complains where own.tsv says
// otherwise. It leaves out those that G2P has other phonemes for by now than sea-g2p had.
func checkVerdicts(c scoredText, d *Dict) (complaints []string) {
	for i, right := range []bool{c.old, c.newest} {
		if d.phonemes(c.sea[i].normalized) != c.sea[i].phonemes {
			continue
		}
		version := []string{"v0.13.1", newestSea}[i]
		if _, now := judge(c.want, c.sea[i].normalized, d); now && !right {
			complaints = append(complaints, fmt.Sprintf("own.tsv: %q: %s reads it right", c.text, version))
		} else if !now && right {
			complaints = append(complaints, fmt.Sprintf("own.tsv: %q: %s reads it wrong", c.text, version))
		}
	}
	return complaints
}

// compareScores counts the texts that are read right, by category. It complains about each
// text that this package reads wrong although v0.13.1 or it itself did better, unless it is
// listed as better otherwise, and about each category in which it is worse than either
// version of sea-g2p, but for those in behind.
func compareScores(texts []scoredText, behind map[string]string, listed []improvement) (table string, complaints []string) {
	type count struct{ all, old, newest, ours int }
	var order []string
	counts, total := map[string]*count{}, &count{}
	for _, c := range texts {
		n := counts[c.category]
		if n == nil {
			n = &count{}
			counts[c.category], order = n, append(order, c.category)
		}
		for _, n := range []*count{n, total} {
			n.all++
			for _, r := range []struct {
				right bool
				n     *int
			}{{c.old, &n.old}, {c.newest, &n.newest}, {c.ours, &n.ours}} {
				if r.right {
					*r.n++
				}
			}
		}
	}

	var b strings.Builder
	line := func(name string, n *count) {
		percent := func(k int) float64 { return 100 * float64(k) / float64(n.all) }
		fmt.Fprintf(&b, "%-8s %5d %8.1f%% %8.1f%% %8.1f%%\n", name, n.all, percent(n.old), percent(n.newest), percent(n.ours))
	}
	fmt.Fprintf(&b, "texts read right\n%-8s %5s %9s %9s %9s\n", "", "texts", "v0.13.1", newestSea, "here")
	complain := func(format string, args ...any) { complaints = append(complaints, fmt.Sprintf(format, args...)) }
	for _, name := range order {
		n := counts[name]
		line(name, n)
		if n.ours < n.old {
			complain("%s: %d right, but %d with v0.13.1", name, n.ours, n.old)
		}
		if _, known := behind[name]; n.ours < n.newest && !known {
			complain("%s: %d right, but %d with the newest sea-g2p", name, n.ours, n.newest)
		} else if n.ours >= n.newest && known {
			complain("%s: no longer behind the newest sea-g2p, so take it out of behindNewest", name)
		}
	}
	line("all", total)
	for _, name := range slices.Sorted(maps.Keys(behind)) {
		if counts[name] == nil {
			complain("behindNewest: no texts of %s", name)
		}
	}

	on := map[string]improvement{}
	for _, b := range listed {
		if b.corpus != scoreCorpus {
			continue
		}
		on[b.text] = b
		if !slices.ContainsFunc(texts, func(c scoredText) bool { return c.text == b.text && c.old && !c.ours }) {
			complain("improvements.tsv: %q is listed in vain", b.text)
		}
	}
	for _, c := range texts {
		b, isListed := on[c.text]
		switch {
		case c.ours && !c.was:
			complain("%q is read right now: note that with VIENEU_TEST_G2P_UPDATE=1", c.text)
		case c.was && !c.ours:
			complain("%q was read right, and now it is %q", c.text, c.normalized)
		case c.old && !c.ours && !isListed:
			complain("%q: v0.13.1 reads it right, and this package does not", c.text)
		case c.old && !c.ours && (b.normalized != c.normalized || b.phonemes != c.phonemes):
			complain("%q:\n got %q\nwant %q, as in improvements.tsv\n got %q\nwant %q", c.text, c.normalized, b.normalized, c.phonemes, b.phonemes)
		}
	}
	return b.String(), complaints
}

func TestCompareScores(t *testing.T) {
	texts := []scoredText{
		{category: "date", text: "1/2", old: true, newest: true},
		{category: "date", text: "3/4", old: false, newest: true},
		{category: "chat", text: "ko", old: false, newest: false, normalized: "ca ô", phonemes: "KO"},
		{category: "chat", text: "k", old: true, newest: true, normalized: "không", phonemes: "K"},
	}
	const inVain = `"k" is listed in vain`
	later := map[string]string{"date": "later"}
	k := improvement{corpus: scoreCorpus, text: "k", normalized: "không", phonemes: "K"}
	for name, c := range map[string]struct {
		was, ours string // a + for each text that is read right
		behind    map[string]string
		listed    []improvement
		want      []string
	}{
		"like v0.13.1":             {"+--+", "+--+", later, nil, nil},
		"behind the newest":        {"+--+", "+--+", nil, nil, []string{"date: 1 right, but 2 with the newest"}},
		"no longer behind":         {"++-+", "++-+", later, nil, []string{"date: no longer behind"}},
		"better than both":         {"++++", "++++", nil, nil, nil},
		"worse in one":             {"+++-", "+++-", nil, nil, []string{`"k": v0.13.1 reads it right`}},
		"worse in one on purpose":  {"+++-", "+++-", nil, []improvement{k}, nil},
		"listed in vain":           {"++++", "++++", nil, []improvement{k}, []string{inVain}},
		"listed but not here":      {"++++", "++++", nil, []improvement{{corpus: scoreCorpus, text: "z"}}, []string{`"z" is listed in vain`}},
		"listed for the parity":    {"++++", "++++", nil, []improvement{{corpus: "own", text: "z"}}, nil},
		"listed with other words":  {"+++-", "+++-", nil, []improvement{{scoreCorpus, "k", "ca", "K", "", ""}}, []string{`"ca"`}},
		"listed with other sounds": {"+++-", "+++-", nil, []improvement{{scoreCorpus, "k", "không", "C", "", ""}}, []string{`"C"`}},
		"worse than v0.13.1":       {"++--", "++--", nil, []improvement{k}, []string{"chat: 0 right, but 1 with v0.13.1", "chat: 0 right, but 1 with the newest"}},
		"worse than we were":       {"++++", "++-+", nil, nil, []string{`"ko" was read right`}},
		// As many as before, but not the same.
		"one for another":     {"+-++", "++-+", nil, nil, []string{`"3/4" is read right now`, `"ko" was read right`}},
		"better than we were": {"++-+", "++++", nil, nil, []string{`"ko" is read right now`}},
		"no such category":    {"++++", "++++", map[string]string{"dates": "later"}, nil, []string{"no texts of dates"}},
	} {
		for i := range texts {
			texts[i].was, texts[i].ours = c.was[i] == '+', c.ours[i] == '+'
		}
		_, got := compareScores(texts, c.behind, c.listed)
		ok := len(got) == len(c.want)
		for i := 0; ok && i < len(got); i++ {
			ok = strings.Contains(got[i], c.want[i])
		}
		if !ok {
			t.Errorf("%s: %q, want %q", name, got, c.want)
		}
	}
}

func TestCheckVerdicts(t *testing.T) {
	d := miniPipeline(t).dict
	said := func(normalized string) seaReading { return seaReading{normalized, d.phonemes(normalized)} }
	changed := seaReading{"này hay", "not what G2P says now"}
	for _, c := range []struct {
		sea         [2]seaReading
		old, newest bool
		want        []string
	}{
		{[2]seaReading{said("này"), said("này hay")}, true, false, nil},
		{[2]seaReading{said("này"), said("này hay")}, false, false, []string{"v0.13.1 reads it right"}},
		{[2]seaReading{said("này"), said("này hay")}, true, true, []string{newestSea + " reads it wrong"}},
		// G2P has changed since, so nobody can tell but by the columns.
		{[2]seaReading{changed, changed}, true, false, nil},
	} {
		got := checkVerdicts(scoredText{text: "này", want: "này", sea: c.sea, old: c.old, newest: c.newest}, d)
		if len(got) != len(c.want) || len(got) == 1 && !strings.Contains(got[0], c.want[0]) {
			t.Errorf("%v: %q, want %q", c.sea, got, c.want)
		}
	}
}

// checkSaid checks texts, each with how it should be read.
func checkSaid(t *testing.T, p *Pipeline, cases [][2]string) {
	t.Helper()
	for _, c := range cases {
		normalized := p.Normalize(c[0])
		if words, language := judge(c[1], normalized, p.dict); !words || !language {
			t.Errorf("%q is read as %q, want %q", c[0], saidWords(normalized, p.dict), c[1])
		}
	}
}

// TestTraps has texts that v0.13.1 reads right and that look like others that it does not.
// A new rule must leave them alone.
func TestTraps(t *testing.T) {
	var cases [][2]string
	for _, row := range readTable(t, filepath.Join("score", "traps.tsv"), "text", "want") {
		cases = append(cases, [2]string{row[0], row[1]})
	}
	checkSaid(t, miniPipeline(t), cases)
	checkSaid(t, openPipeline(t, ""), cases)
}

// TestWriteChanges is for looking at what a change does to ordinary text. With a file of
// texts, one to a line, in VIENEU_TEST_G2P_TEXTS, it writes how each is read now to the
// file in VIENEU_TEST_G2P_OUT. Run on an older commit first, and give the file that it wrote
// there in VIENEU_TEST_G2P_OLD: then only the texts that are read otherwise are written.
// VIENEU_TEST_G2P_DICT is for using the dictionary of sea-g2p.
func TestWriteChanges(t *testing.T) {
	in, out, old := os.Getenv("VIENEU_TEST_G2P_TEXTS"), os.Getenv("VIENEU_TEST_G2P_OUT"), os.Getenv("VIENEU_TEST_G2P_OLD")
	if in == "" || out == "" {
		t.Skip("set VIENEU_TEST_G2P_TEXTS and VIENEU_TEST_G2P_OUT")
	}
	p := openPipeline(t, os.Getenv("VIENEU_TEST_G2P_DICT"))
	texts, err := os.ReadFile(in)
	if err != nil {
		t.Fatal(err)
	}
	var b strings.Builder
	b.WriteString("text\tnormalized\tphonemes\n")
	n := 0
	for text := range strings.Lines(strings.ReplaceAll(string(texts), "\t", " ")) {
		if text = strings.TrimRight(text, "\r\n"); text != "" {
			b.WriteString(text + "\t" + p.Normalize(text) + "\t" + p.Phonemize(text) + "\n")
			n++
		}
	}
	result := b.String()
	if old != "" {
		before, err := os.ReadFile(old)
		if err != nil {
			t.Fatal(err)
		}
		changed, normalized, phonemes, err := changedReadings(string(before), result)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("of %d texts, %d have other words now, and %d only other phonemes", n, normalized, phonemes)
		result = changed
	}
	if err := os.WriteFile(out, []byte(result), 0o666); err != nil {
		t.Fatal(err)
	}
}

// changedReadings compares two files of TestWriteChanges. It returns the rows that differ,
// how many of them do in the normalized text, and how many only in the phonemes.
func changedReadings(old, new string) (changed string, normalized, phonemes int, err error) {
	before, after := strings.Split(old, "\n"), strings.Split(new, "\n")
	if len(before) != len(after) {
		return "", 0, 0, fmt.Errorf("%d lines before, %d now: not the same texts", len(before), len(after))
	}
	var b strings.Builder
	b.WriteString("text\twas\tis\tphonemes were\tphonemes are\n")
	for i := 1; i < len(before)-1; i++ {
		was, is := strings.Split(before[i], "\t"), strings.Split(after[i], "\t")
		if len(was) != 3 || len(is) != 3 || was[0] != is[0] {
			return "", 0, 0, fmt.Errorf("line %d: %q before, %q now: not the same text", i+1, before[i], after[i])
		}
		switch {
		case was[1] != is[1]:
			normalized++
		case was[2] != is[2]:
			phonemes++
		default:
			continue
		}
		b.WriteString(strings.Join([]string{was[0], was[1], is[1], was[2], is[2]}, "\t") + "\n")
	}
	return b.String(), normalized, phonemes, nil
}

func TestChangedReadings(t *testing.T) {
	const head = "text\tnormalized\tphonemes\n"
	old := head + "1/2 kg\tmột trên hai\ta\nđi\tđi\tb\nhọa\thọa\tc\n"
	got, normalized, phonemes, err := changedReadings(old, head+"1/2 kg\tmột phần hai\tA\nđi\tđi\tb\nhọa\thọa\tC\n")
	want := "text\twas\tis\tphonemes were\tphonemes are\n1/2 kg\tmột trên hai\tmột phần hai\ta\tA\nhọa\thọa\thọa\tc\tC\n"
	if err != nil || got != want || normalized != 1 || phonemes != 1 {
		t.Errorf("%q, %d, %d, %v, want %q, 1, 1", got, normalized, phonemes, err, want)
	}
	if got, _, _, err := changedReadings(old, old); err != nil || strings.Count(got, "\n") != 1 {
		t.Errorf("no changes: %q, %v", got, err)
	}
	for name, other := range map[string]string{
		"fewer texts": head + "1/2 kg\tmột phần hai\tA\n",
		"other texts": head + "1/3 kg\tx\ty\nđi\tđi\tb\nhọa\thọa\tC\n",
		"no columns":  head + "1/2 kg\nđi\nhọa\n",
	} {
		if _, _, _, err := changedReadings(old, other); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}
