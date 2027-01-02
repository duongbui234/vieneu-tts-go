package pronounce

import (
	"os"
	"runtime/debug"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/duongbui234/vieneu-tts-go/internal/v3turbo"
)

func TestLookup(t *testing.T) {
	for word, want := range map[string]string{
		"a":               "ɐ", // the first word of the first block
		"shh":             "",
		"instagram":       "ˈɪnstəɡɹˌæm",
		"water":           "wˈɔːɾɚ",
		"kubernetes":      "",
		"microsoft":       "mˈaɪkɹoʊsˌɔft",
		"don't":           "dˈoʊnt",
		"bagels":          "bˈeɪɡəlz",
		"zzzzz":           "",
		"":                "",
		"internationally": "ˌɪntɚnˈæʃənəli",
		"million":         "mˈɪliən",
		"review":          "ɹiːvjˈuː",
	} {
		got, ok := Lookup(word)
		if got != want || ok != (want != "") {
			t.Errorf("%q: %q, %v, want %q", word, got, ok, want)
		}
	}
}

// TestForms has words that are not in the dictionary, but it has words that they are made of.
func TestForms(t *testing.T) {
	for word, want := range map[string]string{
		"bandstands":     "bˈændstændz",
		"backspace":      "", // two words
		"blueprints":     "blˈuːpɹɪnts",
		"bleaches":       "blˈiːtʃᵻz",
		"bandages":       "bˈændɪdʒᵻz",
		"ancestries":     "ˈænsɛstɹiz",
		"asphalted":      "ˈæsfɔltᵻd",
		"backpacked":     "bˈækpækt",
		"bobsledding":    "bˈɑːbslɛdɪŋ",
		"aggregating":    "ˈæɡɹəɡˌeɪɾɪŋ",
		"apprenticing":   "ɐpɹˈɛntɪsɪŋ",
		"abstracting":    "ɐbstɹˈæktɪŋ",
		"cuddling":       "kˈʌdlɪŋ",
		"mythologically": "mˌɪθəlˈɑːdʒɪkli",
		"certaines":      "",
		"boastfully":     "bˈoʊstfəli",
		"authorised":     "ˈɔːθɚɹˌaɪzd",
		"authorisations": "ˌɔːθɚɹɪzˈeɪʃənz",
		"analysing":      "ˈænəlˌaɪzɪŋ",
		"behavioural":    "bᵻhˈeɪviɚɹəl",
		"modelled":       "mˈɑːdəld",
		"levelling":      "lˈɛvəlɪŋ",
		"cottoning":      "kˈɑːʔn̩ɪŋ",
		"finessing":      "fɪnˈɛsɪŋ",
		"controlling":    "kəntɹˈoʊlɪŋ",
		"tablelessness":  "", // once is enough
		"blis":           "",
		"oted":           "",
		"boxs":           "",
	} {
		got, ok := Lookup(word)
		if got != want || ok != (want != "") {
			t.Errorf("%q: %q, %v, want %q", word, got, ok, want)
		}
	}
}

// TestDictionary reads all of it.
func TestDictionary(t *testing.T) {
	words := 0
	before := ""
	find("", func(w, sounds []byte) bool {
		word := string(w)
		if words++; word <= before {
			t.Errorf("%q comes after %q", word, before)
		}
		before = word
		loud := 0
		for _, c := range sounds {
			if int(c) >= len(Sounds) {
				t.Fatalf("%s has the sound %d", word, c)
			}
			if isVowel(c) && stress(c) == 1 {
				loud++
			}
		}
		if isWeak := slices.Contains([]string{"a", "and", "in", "the", "le"}, word); loud != 1 && !(loud == 0 && isWeak) {
			t.Errorf("%s has %d loudest syllables", word, loud)
		}
		if words%997 == 0 {
			var b strings.Builder
			write(&b, string(sounds))
			if got, ok := Lookup(word); !ok || got != b.String() {
				t.Errorf("%q: %q, %v, want %q", word, got, ok, b.String())
			}
		}
		return true
	})
	if words < 120_000 {
		t.Errorf("only %d words", words)
	}
	if size := len(dictData) + len(guessData); size > 4<<20 {
		t.Errorf("%d bytes", size)
	}
}

// TestSoundsAreTokens makes sure that the model knows all letters of the sounds.
func TestSoundsAreTokens(t *testing.T) {
	data, err := os.ReadFile("../../v3turbo/testdata/tokenizer.json")
	if err != nil {
		t.Fatal(err)
	}
	tokenizer, err := v3turbo.LoadTokenizer(data)
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range Sounds {
		for _, r := range s {
			if n := len(tokenizer.Encode(string(r))); n != 1 {
				t.Errorf("%q in %q is %d tokens", r, s, n)
			}
		}
	}
}

func TestEncode(t *testing.T) {
	for i, s := range Sounds {
		if got := Encode(s); got != string([]byte{byte(i)}) {
			t.Errorf("%q: %v, want %d", s, []byte(got), i)
		}
	}
	var b strings.Builder
	if write(&b, Encode("tʃˈɑːkəlᵻt")); b.String() != "tʃˈɑːkəlᵻt" {
		t.Errorf("chocolate became %q", b.String())
	}
	defer func() {
		if recover() == nil {
			t.Error("no panic for a letter that is no sound")
		}
	}()
	Encode("ħ")
}

func TestGuess(t *testing.T) {
	for word, want := range map[string]string{
		"eldric":     "ˈɛldɹɪk",
		"yumeno":     "juːmˈɛnoʊ",
		"filmore":    "fˈɪlmɔːɹ",
		"chunkr":     "tʃˈʌŋkɚ",
		"cefuroxime": "sɛfˈuːɹɑːksˌɪm",
		"xabcxyz":    "",
		"moonxbt":    "",
		"ngonaz":     "ŋˈɑːnˌæz",
		"ngaxbt":     "",
	} {
		if got, ok := Guess(word); got != want || ok != (want != "") {
			t.Errorf("%s: %q, %v, want %q", word, got, ok, want)
		}
	}
}

func TestFixStress(t *testing.T) {
	for sounds, want := range map[string]string{
		"bˈɛtɚ":    "bˈɛtɚ",
		"bˈɛtˈoʊ":  "bˈɛtˌoʊ", // only one is the loudest
		"bɛtˌoʊ":   "bɛtˈoʊ",
		"bətoʊliː": "bətˈoʊliː", // a full vowel rather than "ə"
		"bət":      "bˈʌt",
		"bst":      "bst",
	} {
		var b strings.Builder
		if write(&b, fixStress(Encode(sounds))); b.String() != want {
			t.Errorf("%s: %q, want %q", sounds, b.String(), want)
		}
	}
}

func TestReadOpen(t *testing.T) {
	for word, want := range map[string]string{
		"kinkakuji":  "kˌɪŋkɑːkˈuːdʒi",
		"akane":      "ɑːkˈɑːneɪ",
		"cassara":    "kɑːsˈɑːɹə",
		"fujigorou":  "fˌuːdʒiɡˈɔːɹoʊ",
		"yuujinchou": "juːdʒˈɪntʃoʊ",
		"keisuke":    "keɪsˈuːkeɪ",
		"zemisia":    "", // "ia" may be one syllable or two
		"shougyouka": "ʃoʊɡjˈoʊkə",
		"marine":     "", // not "marineh"
		"honda":      "hˈoʊndə",
		"piza":       "pˈiːzə",
		"teimosa":    "teɪmˈoʊsə",
		"apromaco":   "ˌɑːpɹoʊmˈɑːkoʊ",
		"brancucci":  "bɹɑːnkˈuːtʃi",
		"zo":         "", // one syllable
		"strategi":   "", // no syllable begins so
		"ngotara":    "ŋoʊtˈɑːɹə",
		"binacelo":   "bˌinɑːsˈɛloʊ",
		"paragina":   "pˌɑːɹɑːdʒˈiːnə",
		"kagamine":   "kˌɑːɡɑːmˈiːneɪ",
		"nioshima":   "nˌioʊʃˈiːmə",
		"takemichi":  "tˌɑːkɛmˈiːtʃi",
		"tazarotene": "", // from chemistry
		"gozaimase":  "ɡˌoʊzaɪmˈɑːseɪ",
		"mahamadou":  "", // not Japanese
		"mariana":    "", // "iana" may be two or three
		"":           "",
		"n":          "",
		"'a'a'a":     "",
	} {
		if got, ok := ReadOpen(word); got != want || ok != (want != "") {
			t.Errorf("%q: %q, %v, want %q", word, got, ok, want)
		}
	}
}

func TestReadPinyin(t *testing.T) {
	for word, want := range map[string]string{
		"zhangjiajie": "dʒˌɑːŋdʒjɑːdʒjˈɛ",
		"chaoliang":   "tʃˌaʊljˈɑːŋ",
		"xiudou":      "ʃjˌoʊdˈoʊ",
		"zhou":        "", // one syllable
		"amoxicilin":  "",
		"xenon":       "",
		"likianga":    "", // no "kian"
		"senamuang":   "", // no "muang"
		"quilen":      "",
	} {
		if got, ok := ReadPinyin(word); got != want || ok != (want != "") {
			t.Errorf("%q: %q, %v, want %q", word, got, ok, want)
		}
	}
}

func TestReadLatin(t *testing.T) {
	for word, want := range map[string]string{
		"felidae":       "fˈɛlᵻdˌiː",
		"passeriformes": "pˌæsɚɪfˈɔːɹmiːz",
		"rosaceae":      "ɹˌoʊzˈeɪsiiː",
		"idae":          "",
		"bcidae":        "",
		"drama":         "",
	} {
		if got, ok := ReadLatin(word); got != want || ok != (want != "") {
			t.Errorf("%q: %q, %v, want %q", word, got, ok, want)
		}
	}
}

// TestGuessOnAnything makes sure that odd words are read somehow, with one loudest
// syllable if there is any.
func TestGuessOnAnything(t *testing.T) {
	words := []string{"", "'", "''", "q", "xx", "aaaaaaaaaaaaaaaaaaaaaaaa", "é", "東京", "a b", "A", "\x00", "\xff\xfe", "b'b'b'", strings.Repeat("qx'", 30), strings.Repeat("eau", 30)}
	for a := 'a'; a <= 'z'; a++ {
		for b := 'a'; b <= 'z'; b++ {
			words = append(words, string([]rune{a, b}), string([]rune{b, a, 'a', b, a}), string([]rune{a, b, '\'', 's'}))
		}
	}
	for _, w := range words {
		got, ok := Guess(w)
		if n := strings.Count(got, primary); ok && n != 1 || !ok && got != "" {
			t.Errorf("%q: %q, %v", w, got, ok)
		}
	}
}

func TestGuessIsFast(t *testing.T) {
	if raceEnabled() {
		t.Skip("too slow with the race detector")
	}
	word := strings.Repeat("ka", 5000)
	best := time.Hour
	for range 5 {
		start := time.Now()
		theModel().sounds(word)
		best = min(best, time.Since(start))
	}
	// It takes 0.06 s alone on a machine of 2020.
	if best > time.Second {
		t.Errorf("%d letters take %v", len(word), best)
	}
}

func raceEnabled() bool {
	info, _ := debug.ReadBuildInfo()
	return info != nil && slices.Contains(info.Settings, debug.BuildSetting{Key: "-race", Value: "true"})
}

func TestParseModel(t *testing.T) {
	for n := 0; n < len(guessData); n += 1 + n*n/50 {
		if _, err := ParseModel(guessData[:n]); err == nil {
			t.Errorf("no error for the first %d bytes", n)
		}
	}
	if _, err := ParseModel(guessData + "x"); err == nil {
		t.Error("no error for a byte too many")
	}
}

func BenchmarkLookup(b *testing.B) {
	for b.Loop() {
		Lookup("microsoft")
	}
}

func BenchmarkGuess(b *testing.B) {
	for b.Loop() {
		Guess("zuckerberger")
	}
}
