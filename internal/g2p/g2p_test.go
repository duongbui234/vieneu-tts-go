package g2p

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/duongbui234/vieneu-tts-go/internal/assets"
)

func openPipeline(t testing.TB, path string) *Pipeline {
	t.Helper()
	p, err := NewPipeline(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { p.Close() })
	return p
}

// miniPipeline knows only the words of the texts in testdata.
func miniPipeline(t testing.TB) *Pipeline {
	t.Helper()
	return openPipeline(t, filepath.Join("testdata", "mini_sea_g2p.bin"))
}

// A parityCase is a text, and what VieNeu-TTS 3.9.2 with sea-g2p 0.13.1 makes of it:
// normalized, and its phonemes. Those under "raw" were not normalized.
type parityCase [3]string

func readCorpus(t testing.TB) map[string][]parityCase {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("testdata", "vi_parity_v0131.json"))
	if err != nil {
		t.Fatal(err)
	}
	var corpus map[string][]parityCase
	if err := json.Unmarshal(data, &corpus); err != nil {
		t.Fatal(err)
	}
	if len(corpus["upstream"]) < 2500 || len(corpus["own"]) < 300 || len(corpus["raw"]) < 10 {
		t.Fatalf("%d texts of upstream, %d own ones, %d raw ones", len(corpus["upstream"]), len(corpus["own"]), len(corpus["raw"]))
	}
	return corpus
}

func checkPhonemes(t *testing.T, p *Pipeline, cases []parityCase) {
	t.Helper()
	wrong := 0
	for _, c := range cases {
		normalized, phonemes := p.Normalize(c[0]), p.Phonemize(c[0])
		if normalized == c[1] && phonemes == c[2] {
			continue
		}
		if wrong++; wrong <= 10 {
			t.Errorf("%q:\n got %q\nwant %q\n got %q\nwant %q", c[0], normalized, c[1], phonemes, c[2])
		}
	}
	if wrong > 0 {
		t.Errorf("%d of %d texts are wrong", wrong, len(cases))
	}
}

func TestCompareWithV0131(t *testing.T) {
	corpus := map[string][]parityCase{
		"own": {{"1/2", "một trên hai", "a"}, {"KH", "ca hát", "b"}},
		"raw": {{"go", "", "c"}},
	}
	half := improvement{"own", "1/2", "một phần hai", "A", "slashes", "a fraction"}
	for name, c := range map[string]struct {
		read   map[string][2]string // what differs
		listed []improvement
		want   []string // parts of the complaints
	}{
		"same":             {},
		"listed":           {read: map[string][2]string{"1/2": {"một phần hai", "A"}}, listed: []improvement{half}},
		"not listed":       {read: map[string][2]string{"KH": {"khách hàng", "B"}}, want: []string{`"KH"`}},
		"only phonemes":    {read: map[string][2]string{"KH": {"ca hát", "B"}}, want: []string{`"KH"`}},
		"raw":              {read: map[string][2]string{"go": {"", "C"}}, want: []string{`"go"`}},
		"listed otherwise": {read: map[string][2]string{"1/2": {"nửa", "A"}}, listed: []improvement{half}, want: []string{`"1/2"`}},
		"same again":       {listed: []improvement{half}, want: []string{`"1/2" is the same as v0.13.1 again`}},
		"no such text":     {listed: []improvement{{"own", "1/3", "một phần ba", "A", "slashes", "a fraction"}}, want: []string{`no text "1/3"`}},
		"wrong corpus":     {listed: []improvement{{"raw", "1/2", "một phần hai", "A", "slashes", "a fraction"}}, want: []string{`no text "1/2"`}},
		"listed twice":     {read: map[string][2]string{"1/2": {"một phần hai", "A"}}, listed: []improvement{half, half}, want: []string{`"1/2" twice`}},
		"no reason":        {read: map[string][2]string{"1/2": {"một phần hai", "A"}}, listed: []improvement{{"own", "1/2", "một phần hai", "A", "slashes", ""}}, want: []string{"why"}},
	} {
		got := compareWithV0131(corpus, c.listed, func(name string, old parityCase) (string, string) {
			if new, ok := c.read[old[0]]; ok {
				return new[0], new[1]
			}
			return old[1], old[2]
		})
		if len(got) != len(c.want) {
			t.Errorf("%s: %d complaints, want %d: %q", name, len(got), len(c.want), got)
			continue
		}
		for i, want := range c.want {
			if !strings.Contains(got[i], want) {
				t.Errorf("%s: %q, want one with %s", name, got[i], want)
			}
		}
	}
}

func TestV0131DifferentialParityCorpus(t *testing.T) {
	corpus, listed := readCorpus(t), readImprovements(t)
	check := func(t *testing.T, p *Pipeline) {
		complaints := compareWithV0131(corpus, listed, func(name string, c parityCase) (normalized, phonemes string) {
			if name == "raw" {
				return c[1], p.dict.phonemes(c[0])
			}
			return p.Normalize(c[0]), p.Phonemize(c[0])
		})
		for _, complaint := range complaints[:min(len(complaints), 10)] {
			t.Error(complaint)
		}
		if len(complaints) > 10 {
			t.Errorf("and %d more", len(complaints)-10)
		}
	}
	t.Run("mini", func(t *testing.T) { check(t, miniPipeline(t)) })
	t.Run("real", func(t *testing.T) {
		path := realDictPath(t)
		if err := assets.VerifySHA256(path, "4346e690d0711ebc5231e7a42c5c88aaf6e40377e894b4617c018fd81c6f4096"); err != nil {
			t.Fatal(err)
		}
		check(t, openPipeline(t, path))
	})
}

// An improvement is a text that this package reads unlike sea-g2p v0.13.1 on purpose: what
// it makes of the text, which part of it does so, and why that is better.
type improvement struct{ corpus, text, normalized, phonemes, reader, why string }

// scoreCorpus is the corpus of the improvements to texts of testdata/score.
const scoreCorpus = "score"

// readImprovements reads testdata/improvements.tsv. Its first four columns are quoted as
// in Go, except the name of the corpus, because texts have tabs and invisible characters.
func readImprovements(t testing.TB) []improvement {
	t.Helper()
	var listed []improvement
	for i, row := range readTable(t, "improvements.tsv", "corpus", "text", "normalized", "phonemes", "reader", "why") {
		for c := 1; c <= 3; c++ {
			cell, err := strconv.Unquote(row[c])
			if err != nil {
				t.Fatalf("improvements.tsv: line %d: %s is not quoted", i+2, row[c])
			}
			row[c] = cell
		}
		listed = append(listed, improvement{row[0], row[1], row[2], row[3], row[4], row[5]})
	}
	return listed
}

// readTable reads a file of testdata with tabs between its columns, whose names are in
// the first line.
func readTable(t testing.TB, name string, columns ...string) [][]string {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("testdata", name))
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSuffix(string(data), "\n"), "\n")
	if lines[0] != strings.Join(columns, "\t") {
		t.Fatalf("%s: the columns are %q, want %q", name, lines[0], columns)
	}
	var rows [][]string
	for i, line := range lines[1:] {
		row := strings.Split(line, "\t")
		if len(row) != len(columns) {
			t.Fatalf("%s: line %d has %d columns, want %d", name, i+2, len(row), len(columns))
		}
		rows = append(rows, row)
	}
	return rows
}

// compareWithV0131 reads the texts of the corpus. It returns a complaint for each that is
// not read as by sea-g2p v0.13.1, unless it is listed with that reading, and for each that
// is listed in vain. Improvements to the texts of testdata/score are not its business.
func compareWithV0131(corpus map[string][]parityCase, listed []improvement, read func(corpus string, c parityCase) (normalized, phonemes string)) []string {
	var complaints []string
	complain := func(format string, args ...any) { complaints = append(complaints, fmt.Sprintf(format, args...)) }
	type key struct{ corpus, text string }
	known := map[key]bool{}
	for name, cases := range corpus {
		for _, c := range cases {
			known[key{name, c[0]}] = true
		}
	}
	better := map[key]improvement{}
	for _, b := range listed {
		k := key{b.corpus, b.text}
		if b.reader == "" || b.why == "" {
			complain("improvements.tsv: %q does not say which reader and why", b.text)
		}
		if _, twice := better[k]; twice {
			complain("improvements.tsv: %q twice", b.text)
		} else if b.corpus != scoreCorpus && !known[k] {
			complain("improvements.tsv: no text %q in the corpus %q", b.text, b.corpus)
		}
		better[k] = b
	}
	for _, name := range slices.Sorted(maps.Keys(corpus)) {
		for _, c := range corpus[name] {
			normalized, phonemes := read(name, c)
			b, ok := better[key{name, c[0]}]
			switch same := normalized == c[1] && phonemes == c[2]; {
			case ok && same:
				complain("improvements.tsv: %q is the same as v0.13.1 again", c[0])
			case ok && (normalized != b.normalized || phonemes != b.phonemes):
				complain("%q:\n got %q\nwant %q, as in improvements.tsv\n got %q\nwant %q", c[0], normalized, b.normalized, phonemes, b.phonemes)
			case !ok && !same:
				complain("%q:\n got %q\nwant %q, as v0.13.1, or a line in improvements.tsv\n got %q\nwant %q", c[0], normalized, c[1], phonemes, c[2])
			}
		}
	}
	return complaints
}

// TestCorpusUsesTheTables shows that the corpus has every entry of vi_tables.go and of
// the list of brands, so none of them can have a typing error.
func TestCorpusUsesTheTables(t *testing.T) {
	var b strings.Builder
	for _, c := range readCorpus(t)["own"] {
		b.WriteString(c[0] + "\n")
	}
	// Words with a space around them, as the patterns for most of these want a limit.
	exact := " " + strings.Map(func(r rune) rune {
		if strings.ContainsRune(",\n", r) {
			return ' '
		}
		return r
	}, strings.ReplaceAll(b.String(), ".\n", " ")) + " "
	folded := strings.ToLower(exact)
	check := func(table, text, word string) {
		if !strings.Contains(text, word) {
			t.Errorf("%s: the corpus does not use %q", table, word)
		}
	}
	for _, words := range []map[string]string{expansions, fixedReadings} {
		for word := range words {
			check("replaced", exact, " "+word+" ")
		}
	}
	for _, words := range []wordSetOf{wordAcronyms, englishAcronyms, vietnameseAcronyms} {
		for word := range words {
			check("acronyms", exact, " "+word+" ")
		}
	}
	for _, words := range []map[string]string{letterNames, brands()} {
		for word := range words {
			check("names", folded, " "+word+" ")
		}
	}
	for _, units := range []map[string]string{measureUnits, currencyUnits} {
		for unit := range units {
			check("units", exact, unit+" ")
		}
	}
	for element := range chemicalElements {
		check("elements", exact, element)
	}
	for pair := range englishPairs {
		check("pairs", exact, pair[:len(pair)-1]+"&"+pair[len(pair)-1:]+" ")
	}
	for suffix := range domainSuffixes {
		check("addresses", exact, "vidu."+suffix+" ")
	}
	for domain := range emailDomains {
		check("mail", exact, "@"+domain+" ")
	}
	for _, signs := range []map[rune]string{symbols, superscripts, subscripts} {
		for sign := range signs {
			check("signs", exact, string(sign))
		}
	}
	for sign := range currencySymbols {
		check("money", exact, " "+sign+"2")
	}
	for _, words := range []wordSetOf{dateKeywords, dateLeadWords, mathKeywords, romanKeywords} {
		for word := range words {
			check("keywords", folded, " "+word+" ")
		}
	}
}

// The expected values of these tables are those of sea-g2p v0.13.1, too.
func TestVietnameseV0131NormalizationAndG2P(t *testing.T) {
	checkPhonemes(t, miniPipeline(t), []parityCase{
		{"Đi đâu thế?", "đi đâu thế?", "ɗˈi ɗˈə1w tˈeɜ."},
		{"Đi đâu thế này hả?", "đi đâu thế này hả?", "ɗˈi ɗˈə1w tˈeɜ nˈa2j hˈaː4?"},
		{"x^2 + 3! = 10", "ích mũ hai cộng ba giai thừa bằng mười", "ˈiɜc mˈu5 hˈaːj kˈo6ŋ bˈaː zˈaːj tˈyə2 bˈa2ŋ mˈyə2j."},
		{"125.000đ", "một trăm hai mươi lăm nghìn đồng", "mˈo6t̪ tʃˈam hˈaːj mˈyəj lˈam ŋˈi2n ɗˈo2ŋ."},
		{"2026", "hai nghìn không trăm hai mươi sáu", "hˈaːj ŋˈi2n xˌoŋ tʃˈam hˈaːj mˈyəj sˈaɜw."},
		{"31/12/2026", "ngày ba mươi mốt tháng mười hai năm hai nghìn không trăm hai mươi sáu", "ŋˈa2j bˈaː mˈyəj mˈoɜt̪ tˈaːɜŋ mˈyə2j hˈaːj nˈam hˈaːj ŋˈi2n xˌoŋ tʃˈam hˈaːj mˈyəj sˈaɜw."},
		{"14h30", "mười bốn giờ ba mươi phút", "mˈyə2j bˈoɜn zˈəː2 bˈaː mˈyəj fˈuɜt̪."},
		{"50km/h", "năm mươi ki lô mét trên giờ", "nˈam mˈyəj kˈi lˈo mˈɛɜt̪ tʃˈen zˈəː2."},
		{"25°C", "hai mươi lăm độ xê", "hˈaːj mˈyəj lˈam ɗˈo6 sˈe."},
		{"TP.HCM", "thành phố hồ chí minh", "tˈe-2ɲ fˈoɜ hˈo2 tʃˈiɜ mˈiɲ."},
		{"VNĐ", "vnđ", "vˈeˈɛnəː2đ."},
		{"chạy model trên CPU và API", "chạy model trên <en>c p u</en> và <en>a p i</en>", "tʃˈa6j mˈɑːdəl tʃˈen sˈiː pˈiː jˈuː vˌaː2 ˈeɪ pˈiː ˈaɪ."},
		{"[cười]", "<|emotion_1|>", "<|emotion_1|>."},
		{"[hắng giọng] Xin chào", "<|emotion_3|> xin chào", "<|emotion_3|> sˈin tʃˈaː2w."},
		{"bằng Go.", "bằng go.", "bˈa2ŋ ɣˈɔ."},
		{"ngôn ngữ Go", "ngôn ngữ go", "ŋˈon ŋˈy5 ɣˈɔ."},
		{"Python và Go", "python và go", "pˈaɪθən vˌaː2 ɣˈɔ."},
		{"code Go rất nhanh", "code go rất nhanh", "kˈoʊd ɡˈoʊ ɹˈəɜt̪ ɲˈe-ɲ."},
		{"Go project này", "go project này", "ɡˈoʊ pɹˈɑːdʒɛkt nˈa2j."},
		{"Let's go ăn", "let's go ăn", "lˈɛts ɡˈoʊ ˈan."},
		{"<en>Go</en>", "<en>Go</en>", "ɡˈoʊ."},
		{"", "", ""},
	})
}

func TestCues(t *testing.T) {
	checkPhonemes(t, miniPipeline(t), []parityCase{
		{"Ừ [ CƯỜI ], vui quá", "ừ <|emotion_1|> vui quá", "ˈy2 <|emotion_1|> vˈuj kwˈaːɜ."},
		{"[\u001fthở dài\u00a0] thôi", "<|emotion_2|> thôi", "<|emotion_2|> tˈoj."},
		{"[cu\u031bo\u031b\u0300i] vui", "[cu\u031bo\u031b\u0300i] vui", "kˈyə2j vˈuj."},
		{"[unknown] vui", "[unknown] vui", "ʌnnˈoʊn vˈuj."},
		{"<|emotion_9|>", "<|emotion_9|>", "<|emotion_9|>."},
		{"<|emotion_x|> vui", "nhỏ hơn giá trị tuyệt đối của emotion x lớn hơn vui", "ɲˈɔ4 hˈəːn zˈaːɜ tʃˈi6 t̪wˈiɛ6t̪ ɗˈoɜj kˌuə4 ɪmˈoʊʃən ˈiɜc lˈəːɜn hˈəːn vˈuj."},
		{"<|emotion_٣|>!", "<|emotion_٣|> !", "<|emotion_٣|>."},
		{"[[cười]] vui", "[[cười] vui", "kˈyə2j vˈuj."},
		{"[cười vui", "cười vui", "kˈyə2j vˈuj."},
		{"cười] vui", "cười vui", "kˈyə2j vˈuj."},
		{"[] vui [ ]", "vui [ ]", "vˈuj."},
		{"[cười][thở dài] [chuckle]", "<|emotion_1|> <|emotion_2|> <|emotion_1|>", "<|emotion_1|> <|emotion_2|> <|emotion_1|>."},
		{"[cười] \u001c\n [thở dài]", "<|emotion_1|> <|emotion_2|>", "<|emotion_1|> <|emotion_2|>."},
		{`vui [cười], rồi [thở dài]. "Thôi"`, "vui <|emotion_1|> rồi <|emotion_2|> . thôi", "vˈuj <|emotion_1|> ɹˈo2j <|emotion_2|>. tˈoj."},
		{"[cười] - vui", "<|emotion_1|> vui", "<|emotion_1|> vˈuj."},
		{"[cười] (vui)", "<|emotion_1|> vui", "<|emotion_1|> vˈuj."},
		{"3. [cười] Một hai ba bốn năm sáu", "ba. <|emotion_1|> một hai ba bốn năm sáu", "bˈaː, <|emotion_1|> mˈo6t̪ hˈaːj bˈaː bˈoɜn nˈam sˈaɜw."},
		{"đi [1, 2] và [\ncười\n]", "đi [1, 2] và <|emotion_1|>", "ɗˈi mˈo6t̪, hˈaːj vˌaː2 <|emotion_1|>."},
		{"[cười] một hai ba bốn năm?", "<|emotion_1|> một hai ba bốn năm?", "<|emotion_1|> mˈo6t̪ hˈaːj bˈaː bˈoɜn nˈam?"},
		{"một hai ba bốn năm [cười]", "một hai ba bốn năm <|emotion_1|>", "mˈo6t̪ hˈaːj bˈaː bˈoɜn nˈam <|emotion_1|>."},
	})
}

// TestUnknownWords has words that the dictionary lacks. They are to be read like the
// words or the syllables beside them, or with the sounds there. Our own dictionary has some of
// them, lacks the parts of others, and finds their accents for some Vietnamese parts.
func TestUnknownWords(t *testing.T) {
	check := func(t *testing.T, d *Dict, isOwn bool, except string) {
		for _, row := range readTable(t, "unknown_words.tsv", "word", "as", "reading") {
			word, lang, want := row[0], map[string]language{"en": english, "vi": vietnamese}[row[1]], row[2]
			if strings.Contains(" "+except+" ", " "+word+" ") {
				continue
			}
			if _, known := d.lookup(word, english); known {
				if !isOwn {
					t.Errorf("the dictionary has %q", word)
				}
				continue
			}
			if row[1] != "sounds" {
				var parts []string
				for part := range strings.FieldsSeq(row[2]) {
					phonemes, known := d.lookup(part, lang)
					if !known {
						t.Errorf("the dictionary lacks %q", part)
					}
					parts = append(parts, phonemes)
				}
				want = strings.Join(parts, " ")
			}
			if got := d.readUnknown(word, english); got != want {
				t.Errorf("%s: %q, want %q as %q", word, got, want, row[2])
			}
		}
	}
	t.Run("mini", func(t *testing.T) { check(t, miniPipeline(t).dict, false, "") })
	t.Run("real", func(t *testing.T) { check(t, openPipeline(t, realDictPath(t)).dict, false, "") })
	t.Run("own", func(t *testing.T) {
		check(t, ownDict(t), true, "kisugame takahome cyclophora endogastra jennypham tonytruong dulichphuot")
	})
}

// TestReadWithOwnDict has words that the dictionary of this package lacks.
func TestReadWithOwnDict(t *testing.T) {
	d := ownDict(t)
	for word, want := range map[string]string{
		"kva": "kˌeɪvˌiːˈeɪ", "wti": "dˌʌbəljˌuːtˌiːˈaɪ", "adc": "ˌeɪdˌiːsˈiː", "etf": "ˌiːtˌiːˈɛf", "gbu": "dʒˌiːbˌiːjˈuː",
		// Those before are abbreviations that nobody can say as words. These can be said.
		"vlog": "vlˈɑːɡ", "kube": "kjˈuːb", "nhim": "ɲˈim",
		"runtime": "ɹˈʌn tˈaɪm",
	} {
		if got := d.phonemes(word); got != want {
			t.Errorf("%s: %q, want %q", word, got, want)
		}
	}
}

// TestReadName has what is no name.
func TestReadName(t *testing.T) {
	d := miniPipeline(t).dict
	for _, word := range []string{"", "'", "vlxx", "東京", "ab1", "xabcxyz", "abc'v", "a'b'c", "x's's", strings.Repeat("ka", 21)} {
		if phonemes, ok := d.readName(word); ok {
			t.Errorf("%q: %q", word, phonemes)
		}
	}
}

// TestPhonemes has texts that were not normalized.
func TestPhonemes(t *testing.T) {
	checkReadings(t, miniPipeline(t).dict.phonemes, [][2]string{
		{"go", "ɡˈoʊ"},
		{"a", "ɐ"},
		{"I can do it", "ˈaɪ kˈæn dˈuː ɪt"},
		{"can go và", "kˈaːn ɣˈɔ vˌaː2"},
		{"go và", "ɣˈɔ vˌaː2"},
		{"và go", "vˌaː2 ɣˈɔ"},
		{"ok go thôi", "ˌoʊkˈeɪ ɡˈoʊ tˈoj"},
		{"ok, go, thôi", "ˌoʊkˈeɪ, ɡˈoʊ, tˈoj"},
		{"ok. go thôi", "ˌoʊkˈeɪ. ɣˈɔ tˈoj"},
		{"ok (go) thôi", "ˌoʊkˈeɪ ɣˈɔ tˈoj"},
		{"tôi go; ok", "t̪ˈoj ɣˈɔ, ˌoʊkˈeɪ"},
		{"muốn go to market", "mˈuəɜn ɡˈoʊ tuː mˈɑːɹkɪt"},
		{"ok a tôi", "ˌoʊkˈeɪ ˈaː t̪ˈoj"},
		{"ok a, can tôi", "ˌoʊkˈeɪ ɐ, kˈæn t̪ˈoj"},
		{"tôi i ok", "t̪ˈoj ˈaɪ ˌoʊkˈeɪ"},
		{"tôi go can ok", "t̪ˈoj ɡˈoʊ kˈæn ˌoʊkˈeɪ"},
		{"tôi go can và ok", "t̪ˈoj ɣˈɔ kˈaːn vˌaː2 ˌoʊkˈeɪ"},
		{"<en>a</en> a cat", "ˈeɪ ɐ kˈæt"},
		{"<en>go, “can” (me)… a: b; c</en> và", "ɡˈoʊ, kˈæn mˈiː. ˈeɪ, bˈiː, sˈiː vˌaː2"},
		{"<en>tôi go</en>", "t̪ˈoj ɡˈoʊ"},
		{"<EN> Go </en> đi", "ɡˈoʊ ɗˈi"},
		{"<en>go <en>can</en></en>", "ɡˈoʊ kˈæn ˈɛn"},
		{"<en></en> go", "ɡˈoʊ"},
		{"<en>go", "ˈɛn ɣˈɔ"},
		{"go</en> và", "ɣˈɔ ˈɛn vˌaː2"},
		{"<en>go\ncan</en> và", "ˈɛn ɣˈɔ kˈaːn ˈɛn vˌaː2"},
		{"let’s GO", "lˈɛts ɡˈoʊ"},
		{"it's 'go' rồi", "ɪts ɡˈoʊ ɹˈo2j"},
		{"đi ''đi''", "ɗˈi ɗˈi"},
		{"Tôi/ok-go_và", "t̪ˈoj ˌoʊkˈeɪ ɣˈɔ _ vˌaː2"},
		{"... ,, đi ,,, .. ! ? ;: !!", "., ɗˈi,.!?,!!"},
		{"5 và ½ 你好 ²", "5 vˌaː2 你好"},
		{"chunkr", "tʃˈʌŋkɚ"},
		{"qwrtpsd", "kjˈuː dˈʌbəljˌuːˈɑːɹtˈiː pˈiːˈɛsdˈiː"},
		{"zzz", "zˌiːzˌiːzˈiː"},
		{"finetuning", "fˈaɪn tˈuːnɪŋ"},
		{"xinchàobạn", "sˈin tʃˈaː2w bˈaː6n"},
		{"ŋˈa", "ˈɛŋɡˈˈeɪ"},
		{"go2go", "ɡˈoʊ 2 ɡˈoʊ"},
		{"tôi'đi", "t̪ˈoj ' ɗˈi"},
		{"\u0301go", "\u0301 ɡˈoʊ"},
		{"a\u200db", "ˈeɪ\u200dbˈiː"},
		{"", ""},
		{"  \n", ""},
		{"‥ ․ đi … đi", ". ɗˈi. ɗˈi"},
	})
}

// TestHalfKnownWord has a dictionary with entries that the real one lacks: words of two
// languages with the phonemes of only one.
func TestHalfKnownWord(t *testing.T) {
	d, err := parseDict(string(seapFile(2, [][2]string{{"chà", "C"}}, [][3]string{{"ab", "V", ""}, {"ba", "", "E"}, {"bcab", "L", "M"}, {"c", "K", "S"}})))
	if err != nil {
		t.Fatal(err)
	}
	checkReadings(t, d.phonemes, [][2]string{
		{"<en>ab ba</en>", "ˈæb E"}, // "ab" is from our own dictionary
		{"chà ab ba", "C V "},
	})
	checkReadings(t, func(s string) string { return d.cutWord(s, english) }, [][2]string{
		{"abba", "V E"},
		{"abcd", "V Sd"},
		{"bcabx", "M x"},
	})
}

// TestUntidyDictionary has entries that the pinned dictionary does not have: without
// phonemes, with spaces around them, and with the mark of English words in a
// Vietnamese reading. The expected values are what sea-g2p makes of this dictionary.
func TestUntidyDictionary(t *testing.T) {
	d, err := parseDict(string(seapFile(2,
		[][2]string{{"chà", "C"}, {"q", " "}, {"qa", " Q "}, {"w", ""}, {"x", " X "}},
		[][3]string{{"ab", " V ", " <en>E "}, {"b", " <en>B ", "<en>b"}, {"z", "", ""}})))
	if err != nil {
		t.Fatal(err)
	}
	checkReadings(t, d.phonemes, [][2]string{
		{"đb", "đB"},
		{"đbx chà", "đBX C"},
		{"đz chà", "đ C"},
		{"wđ", "đ"},
		{"đw", "đ"},
		{"đbđb chà", "đ BđB C"},
		{"qq", ""},
		{"qqqq đi", " đi"},
		{"xw xw", "X X"},
		{"qqđ", "đ"},
		{"zqw, chà", ", C"},
		{"q b", " <en>B"},
		{"<en>q b ab</en>", " b E"},
		{"chà ab", "C V"},
	})
	if got := d.cutWord("qab", english); got != "Q b" {
		t.Errorf("qab: %q", got)
	}
}

func TestNewPipelineErrors(t *testing.T) {
	path := filepath.Join(t.TempDir(), "none.bin")
	if p, err := NewPipeline(path); !errors.Is(err, fs.ErrNotExist) || p != nil || !strings.Contains(err.Error(), path) {
		t.Errorf("%v, %v", p, err)
	}
}

func TestUseAfterClose(t *testing.T) {
	p := openPipeline(t, filepath.Join("testdata", "mini_sea_g2p.bin"))
	if err := errors.Join(p.Close(), p.Close()); err != nil {
		t.Error(err)
	}
	for name, use := range map[string]func(string) string{"Normalize": p.Normalize, "Phonemize": p.Phonemize} {
		for _, text := range []string{"đi", "[cười]", ""} {
			func() {
				defer func() {
					if got := recover(); got != "g2p: the Pipeline is used after Close" {
						t.Errorf("%s(%q): %v", name, text, got)
					}
				}()
				t.Errorf("%s(%q) gives %q", name, text, use(text))
			}()
		}
	}
}

func TestPathologicalTextInputs(t *testing.T) {
	t.Run("own", func(t *testing.T) { checkPathologicalTexts(t, openPipeline(t, "")) })
	t.Run("mini", func(t *testing.T) { checkPathologicalTexts(t, miniPipeline(t)) })
}

func checkPathologicalTexts(t *testing.T, p *Pipeline) {
	size := 10_000
	if raceEnabled() {
		size = 1000
	}
	check := func(read func(string) string, text string) {
		t.Helper()
		start := time.Now()
		if got := read(text); !utf8.ValidString(got) {
			t.Errorf("%.40q is not UTF-8", text)
		}
		// Some 100 times what it takes.
		if took := time.Since(start); took > 10*time.Second {
			t.Errorf("%.40q takes %v", text, took)
		}
	}
	for _, text := range []string{"", "   \t\n", "…...", "😀🚀你好\x00\x07", "[unknown_tag]", "<en>unclosed", "\xff\xfe\x00", "[\xe1\xba]", "[", "]", "[]"} {
		check(p.Normalize, text)
		check(p.Phonemize, text)
	}
	long := func(unit string) string { return strings.Repeat(unit, size/utf8.RuneCountInString(unit)) }
	for _, unit := range repeated { // TestPathologicalText normalizes them
		check(p.Phonemize, long(unit))
	}
	for _, unit := range []string{
		"x", "đ", "go ", "go, ", "go. ", "[", "[a", "[]", "[cười]", "[cười] a ", "[ ]a", "<en>", "<en>a", "<en>a</en>",
		"</en>", "a'", "'", "nghiêng", "finetune", "\u0301", "\u200d", "你", "<|emotion_", "<|emotion_1|>", "qwrtpsdfg",
	} {
		check(p.Normalize, long(unit))
		check(p.Phonemize, "[cười] đi "+long(unit))
		check(p.dict.phonemes, long(unit))
	}
}

func TestPhonemizeConcurrently(t *testing.T) {
	p := openPipeline(t, "")
	cases := readCorpus(t)["own"]
	var got [8][200]string
	var wg sync.WaitGroup
	for i := range got {
		wg.Go(func() {
			for n := range got[i] {
				got[i][n] = p.Phonemize(cases[(i*53+n)%len(cases)][0])
			}
		})
	}
	wg.Wait()
	for i := range got {
		for n, got := range got[i] {
			text := cases[(i*53+n)%len(cases)][0]
			if want := p.Phonemize(text); got != want {
				t.Errorf("%q: %q, want %q", text, got, want)
			}
		}
	}
}

func FuzzPhonemize(f *testing.F) {
	for i, c := range readCorpus(f)["own"] {
		if i%5 == 0 {
			f.Add(c[0])
		}
	}
	p := openPipeline(f, "")
	f.Fuzz(func(t *testing.T, text string) {
		p.Normalize(text)
		if got := p.Phonemize(text); !utf8.ValidString(got) || strings.Contains(got, "..") || strings.Contains(got, " ,") {
			t.Errorf("%q: %q", text, got)
		}
		p.dict.phonemes(strings.ToValidUTF8(text, ""))
	})
}

func benchmarkPhonemize(b *testing.B, text string) {
	p := openPipeline(b, "")
	b.ReportAllocs()
	for b.Loop() {
		p.Phonemize(text)
	}
}

func BenchmarkPhonemizeSentence(b *testing.B) { benchmarkPhonemize(b, benchSentence) }

func BenchmarkPhonemize10000(b *testing.B) {
	benchmarkPhonemize(b, strings.Repeat(benchSentence, 41))
}

func BenchmarkPhonemizeUnknownWord(b *testing.B) {
	benchmarkPhonemize(b, strings.Repeat("nghiêngfinetune", 666))
}
