package vieneu

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/duongbui234/vieneu-tts-go/internal/g2p"
)

// miniDict is a dictionary with the words of the tests of internal/g2p.
var miniDict = filepath.Join("internal", "g2p", "testdata", "mini_sea_g2p.bin")

func miniPipeline(t testing.TB) *g2p.Pipeline {
	t.Helper()
	p, err := g2p.NewPipeline(miniDict)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { p.Close() })
	return p
}

func split(t testing.TB, text string, normalize func(string) string) []textChunk {
	t.Helper()
	chunks, err := splitText(context.Background(), text, normalize)
	if err != nil {
		t.Fatal(err)
	}
	return chunks
}

// asIs is for texts that need no normalizing.
func asIs(s string) string { return strings.ToLower(s) }

var gapNames = map[gap]string{insideSentence: "minor", betweenSentences: "sentence", betweenParagraphs: "para", atPauseMark: "pause"}

// describe returns the texts of chunks and the names of the gaps between them.
func describe(chunks []textChunk) (texts, gaps []string) {
	texts, gaps = []string{}, []string{}
	for i, c := range chunks {
		texts = append(texts, c.text)
		if i > 0 {
			gaps = append(gaps, gapNames[c.before])
		}
	}
	return texts, gaps
}

func wantChunks(t *testing.T, got []textChunk, texts, gaps []string) {
	t.Helper()
	gotTexts, gotGaps := describe(got)
	if !slices.Equal(gotTexts, texts) || !slices.Equal(gotGaps, gaps) {
		t.Errorf("got  %q %q\nwant %q %q", gotTexts, gotGaps, texts, gaps)
	}
}

// TestChunkVietnameseText compares with the official package, whose answers are in
// testdata/chunks.json.
func TestChunkVietnameseText(t *testing.T) {
	data, err := os.ReadFile(filepath.Join("testdata", "chunks.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cases [][3]json.RawMessage
	if err := json.Unmarshal(data, &cases); err != nil || len(cases) < 20 {
		t.Fatalf("%d cases, error %v", len(cases), err)
	}
	p := miniPipeline(t)
	for _, c := range cases {
		var text string
		var texts, gaps []string
		if err := errors.Join(json.Unmarshal(c[0], &text), json.Unmarshal(c[1], &texts), json.Unmarshal(c[2], &gaps)); err != nil {
			t.Fatal(err)
		}
		got := split(t, text, p.Normalize)
		wantChunks(t, got, texts, gaps)
		for _, c := range got {
			// A little more than maxChunk is fine where a few words would be left.
			if n := utf8.RuneCountInString(c.text); n > maxChunk+tailSlack+minChunk+1 {
				t.Errorf("a chunk of %d characters: %q", n, c.text)
			}
		}
	}
}

func TestPauseMarks(t *testing.T) {
	const one, two = "câu đầu tiên của bài này.", "câu cuối cùng của bài này."
	for _, c := range []struct {
		text        string
		texts, gaps []string
	}{
		{one + "\n" + two, []string{one, two}, []string{"para"}},
		{one + "\n…..\n" + two, []string{one, two}, []string{"pause"}},
		{one + "\n\n***\n\n" + two, []string{one, two}, []string{"pause"}},
		{one + "\n=====\n" + two, []string{one, two}, []string{"pause"}},
		{one + "\n...\n* * *\n- - -\n" + two, []string{one, two}, []string{"pause"}},
		{"...\n" + one + "\n---\n", []string{one}, nil},
		{"…..", nil, nil},
		// A cue is something to say.
		{one + "\n[cười]\n" + two, []string{one + " <|emotion_1|>.", two}, []string{"para"}},
		// A short line goes to the side without the mark, if there is one.
		{one + "\nhết.\n***\n" + two, []string{one + " hết.", two}, []string{"pause"}},
		{one + "\n***\nhai.\n" + two, []string{one, "hai. " + two}, []string{"pause"}},
		{"một.\n***\n" + two, []string{"một. " + two}, nil},
	} {
		p := miniPipeline(t)
		wantChunks(t, split(t, c.text, p.Normalize), c.texts, c.gaps)
	}
	if got := split(t, one+"\nkhông\n"+two, func(s string) string { return strings.ReplaceAll(s, "không", "") }); len(got) != 2 || got[1].before != atPauseMark {
		t.Errorf("a line that the normalizer leaves empty: %v", got)
	}
}

func TestOverlongSentence(t *testing.T) {
	longest := 0
	count := func(s string) string {
		longest = max(longest, utf8.RuneCountInString(s))
		return s
	}
	words := func(chunks []textChunk) string {
		texts, _ := describe(chunks)
		return strings.NewReplacer(" ", "", ".", "").Replace(strings.Join(texts, ""))
	}
	for name, text := range map[string]string{
		"words":             strings.Repeat("ơi ", 5000),
		"no space":          strings.Repeat("ơ", 5000),
		"spaces at the cut": strings.Repeat("ơ", maxSentence) + "    " + strings.Repeat("ơ", 50),
	} {
		longest = 0
		got := split(t, text, count)
		if longest > maxSentence || longest < maxSentence-3 {
			t.Errorf("%s: normalized up to %d characters at once, want about %d", name, longest, maxSentence)
		}
		if words(got) != strings.ReplaceAll(text, " ", "") {
			t.Errorf("%s: the words changed", name)
		}
	}

	// In a long quotation, the ends of its sentences are the best place.
	quote := "“" + strings.Repeat("một câu trong ngoặc. ", 150) + "hết”"
	var parts []string
	split(t, quote, func(s string) string { parts = append(parts, s); return s })
	if len(parts) != 2 || !strings.HasSuffix(parts[0], "ngoặc.") || !strings.HasPrefix(parts[1], "một câu") {
		t.Errorf("a long quotation is cut into %d parts", len(parts))
	}
	// Up to the limit it stays whole, as in the official package.
	parts = nil
	split(t, quote[:len("“")]+strings.Repeat("một câu trong ngoặc. ", 90)+"hết”", func(s string) string { parts = append(parts, s); return s })
	if len(parts) != 1 {
		t.Errorf("a quotation is cut into %d parts", len(parts))
	}
}

func TestSplitLong(t *testing.T) {
	word := strings.Repeat("a", 30)
	for _, c := range []struct {
		part  string
		limit int
		want  []string
	}{
		{"", 20, nil},
		{"một hai", 20, []string{"một hai"}},
		// A word is never cut, and neither is English.
		{word + " b", 20, []string{word, "b"}},
		{"x <en>machine learning model</en> y", 20, []string{"x", "<en>machine learning model</en>", "y"}},
		{"x <en>machine learning model", 20, []string{"x <en>machine", "learning model"}},
		// Before a connecting word, but not between two that belong together.
		{"tôi đi chợ mua rau và nấu cơm", 20, []string{"tôi đi chợ mua rau", "và nấu cơm"}},
		{"anh ấy ngủ sau khi ăn xong cơm", 20, []string{"anh ấy ngủ", "sau khi ăn xong cơm"}},
		// Not inside of a number.
		{"có hai nghìn không trăm ba mươi mốt người", 36, []string{"có hai nghìn không trăm ba mươi mốt", "người"}},
	} {
		if got := splitLong(c.part, c.limit); !slices.Equal(got, c.want) {
			t.Errorf("%q: got %q, want %q", c.part, got, c.want)
		}
	}
}

func TestCutChunk(t *testing.T) {
	c := newTextChunk("một hai ba bốn năm sáu bảy tám chín mười, mười một mười hai mười ba.", atPauseMark)
	got := cutChunk(c)
	if len(got) < 2 || got[0].before != atPauseMark || got[1].before == atPauseMark {
		t.Errorf("got %v", got)
	}
	for _, p := range got {
		if !strings.ContainsAny(p.text[len(p.text)-1:], ".,") {
			t.Errorf("%q has no end", p.text)
		}
	}
	giant := newTextChunk(strings.Repeat("ơ", 300)+".", betweenSentences)
	got = cutChunk(giant)
	if len(got) != 2 || got[0].text != strings.Repeat("ơ", 150)+"." && got[0].text != strings.Repeat("ơ", 151)+"." {
		t.Errorf("a word of 300 letters: %v", got)
	}
	if got := cutChunk(newTextChunk("một hai ba.", betweenSentences)); got != nil {
		t.Errorf("a short chunk was cut: %v", got)
	}
}

// TestCutChunkMakesProgress has texts with one word, or what counts as one, that is most
// of them. Without progress the cutting would not end.
func TestCutChunkMakesProgress(t *testing.T) {
	long := strings.Repeat("ơ", 200)
	for name, text := range map[string]string{
		"English":               "<en>" + strings.Repeat("xqz ", 50) + "</en>.",
		"English without space": "<en>" + long + "</en>",
		"long word in English":  "<EN>a " + long + " b</EN>.",
		"nested tags":           "<en><en>" + strings.Repeat("xqz ", 50) + "</en></en>.",
		"word":                  long + " a.",
		"word at the end":       "a " + long + ".",
		"shortest":              strings.Repeat("ơ", 2*minChunk-2) + ".",
		"shortest English":      "<en>" + strings.Repeat("o", 2*minChunk-10) + "</en>",
	} {
		size := utf8.RuneCountInString(text)
		parts := cutChunk(newTextChunk(text, betweenSentences))
		if len(parts) < 2 {
			t.Errorf("%s: %d parts", name, len(parts))
		}
		for _, p := range parts {
			if n := utf8.RuneCountInString(p.text); n > size*3/4+1 {
				t.Errorf("%s: a part of %d characters from %d: %q", name, n, size, p.text)
			}
		}
	}

	// Both halves of an English part are English, and no word is cut.
	parts := cutChunk(newTextChunk("<en>"+strings.Repeat("machine learning ", 8)+"</en>.", betweenSentences))
	words := 0
	for _, p := range parts {
		if p.text == "." {
			continue
		}
		inner, ok := strings.CutPrefix(p.text, "<en>")
		inner, ok2 := strings.CutSuffix(inner, "</en>.")
		if !ok || !ok2 {
			t.Errorf("%q is not English", p.text)
		}
		for _, w := range strings.Fields(inner) {
			if words++; w != "machine" && w != "learning" {
				t.Errorf("the word %q in %q", w, p.text)
			}
		}
	}
	if words != 16 {
		t.Errorf("%d words, want 16", words)
	}
}

func TestManyCues(t *testing.T) {
	// As the official package does, they are put together, but not without end.
	const n = 20_000
	got := split(t, strings.Repeat("[cười]\n", n), miniPipeline(t).Normalize)
	total := 0
	for _, c := range got {
		total += strings.Count(c.text, "<|emotion_1|>")
		if len(c.text) > 2*maxChunk {
			t.Fatalf("a chunk of %d bytes", len(c.text))
		}
	}
	if total != n {
		t.Errorf("%d cues, want %d", total, n)
	}
}

func TestSplitIsCancelled(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	calls := 0
	_, err := splitText(ctx, "Một. Hai. Ba.", func(s string) string {
		calls++
		cancel()
		return asIs(s)
	})
	if err != context.Canceled || calls != 1 {
		t.Errorf("error %v after %d sentences", err, calls)
	}
}
