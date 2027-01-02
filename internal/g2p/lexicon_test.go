package g2p

import (
	"strings"
	"testing"

	"github.com/duongbui234/vieneu-tts-go/internal/g2p/pronounce"
)

// ownDict opens the dictionary of this package.
func ownDict(t testing.TB) *Dict {
	t.Helper()
	d, err := OpenDict("")
	if err != nil {
		t.Fatal(err)
	}
	return d
}

func TestOwnDict(t *testing.T) {
	d := ownDict(t)
	for word, want := range map[string]string{
		"trường": "tʃˈyə2ŋ", "không": "xˌoŋ",
		"model": "<en>mˈɑːdəl", "school": "<en>skˈuːl",
		// a surname in the English dictionary, and words that are common in both languages
		"trang": "tʃˈaːŋ", "con": "kˌɔn", "qua": "kwˈaː",
		// as people write for fun
		"zậy": "zˈəɪ6", "fải": "fˌaː4j", "wên": "kwˈen", "jờ": "zˈəː2",
		// Nobody writes these in Vietnamese, but for a missing accent.
		"khong": "xˌoŋ", "nguoi": "ŋˈyə2j", "duoc": "ɗˌyə6c", "viet": "vˈiɛ6t̪", "truong": "tʃˈyə2ŋ",
		"top": "<en>tˈɑːp", "chat": "<en>tʃˈæt",
		"kong": "<en>kˈɔŋ", "đ": "ɗˈe",
		"tv": "<en>tˌiːvˈiː", "hlv": "<en>ˌeɪtʃˌɛlvˈiː", "axit": "ˈaː sˈiɜt̪", "axít": "ˈaː sˈiɜt̪", "zích": "zˈiɜc", "collagen": "<en>kˈɑːlədʒən", "zoé": "<en>zˈoʊi",
	} {
		if got, ok := d.LookupMerged(word); !ok || got != want {
			t.Errorf("%s: %q %v, want %q", word, got, ok, want)
		}
		if vi, en, ok := d.LookupCommon(word); ok {
			t.Errorf("%s is in both languages: %q %q", word, vi, en)
		}
	}
	for word, want := range map[string][2]string{
		"go": {"ɣˈɔ", "ɡˈoʊ"}, "ban": {"bˈaːn", "bˈæn"}, "can": {"kˈaːn", "kˈæn"}, "pin": {"pˈin", "pˈɪn"}, "net": {"nˈɛɜt̪", "nˈɛt"},
		"hat": {"hˈaːɜt̪", "hˈæt"}, "hoc": {"hˈɔ6k", ""}, "de": {"zˈɛ", "də"},
		"a": {"ˈaː", "ˈeɪ"}, "b": {"bˈe", "bˈiː"}, "q": {"kwˈi", "kjˈuː"}, "x": {"ˈiɜc", "ˈɛks"}, "w": {"vˈe kˈɛɜp", "dˈʌbəljˌuː"},
	} {
		vi, en, ok := d.LookupCommon(word)
		if want[1] == "" { // only Vietnamese after all
			vi, ok = d.LookupMerged(word)
			en = ""
		}
		if !ok || vi != want[0] || en != want[1] {
			t.Errorf("%s: %q %q %v, want %q", word, vi, en, ok, want)
		}
	}
	for _, word := range []string{"", "yumeno", "càp", "Trang", "1", "xyz"} {
		if got, ok := d.LookupMerged(word); ok {
			t.Errorf("%q is read %q", word, got)
		}
		if vi, en, ok := d.LookupCommon(word); ok {
			t.Errorf("%q is read %q and %q", word, vi, en)
		}
	}
}

// TestReadAs has texts that the dictionary of this package is to read like others.
func TestReadAs(t *testing.T) {
	p := openPipeline(t, "")
	for text, same := range map[string]string{
		// Names and words with accents that are not Vietnamese ones.
		"Félix": "Felix", "Hermès": "Hermes", "Eugène": "Eugene", "cliché": "cliche", "Beyoncé": "Beyonce", "Mbappé": "Mbappe",
		"Pokémon": "Pokemon", "Hernández": "Hernandez", "Rhône": "Rhone", "Genève": "Geneve", "José": "Jose", "Müller": "Muller",
		// These are.
		"khí nitơ": "khí ni tơ", "ôtô": "ô tô", "phôtô": "phô tô", "xinchào": "xin chào", "Phaolô": "Phao lô", "muối iot": "muối i ốt",
		"Krông Pắk": "cờ rông pắc",
		// A text without any accent lacks them.
		"Toi khong biet": "Tôi không biết", "Toi la Nam": "Tôi la Nam", "Cam on ban": "Cam ơn ban", "Ten toi la Nam": "Tên tôi la Nam",
		"them mot ly": "thêm một ly", "doc bao": "đọc bao", "It depends on them": "<en>It depends on them</en>",
		"cài git đi": "cài <en>git</en> đi", "viết doc cho anh": "viết <en>doc</en> cho anh",
		"Aptech": "<en>app tech</en>", "Kog'Maw": "<en>kog maw</en>", "Kha'Zix": "kha <en>zix</en>",
	} {
		if got, want := p.Phonemize(text), p.Phonemize(same); got != want {
			t.Errorf("%q: %q, want %q as %q", text, got, want, same)
		}
	}
	for text, want := range map[string]string{
		// These words have no accent, and are not those that often lack it.
		"chuyện đã nguôi ngoai": "ŋwˈaːj.", "nó toi rồi": "t̪ˈɔj ɹˈo2j.", "cảng Tân Cang": "kˈaːŋ.", "món chem chép": "tʃˈɛm tʃˈɛɜp.",
		"vui quá, dzui quá": "zˈuj kwˈaːɜ.", "tuyên bố DOC": "ɗˈe ˈo sˈe.",
		"vscode": "vˈiːɛs kˈoʊd.", "youtubers": "jˈuːtuːbɚz.",
	} {
		if got := p.Phonemize(text); !strings.HasSuffix(got, want) {
			t.Errorf("%q: %q, want %q", text, got, want)
		}
	}
}

func TestStartsWord(t *testing.T) {
	d := ownDict(t)
	for prefix, want := range map[string]bool{
		"trườ": true, "nghiêng": true, "internati": true, "international": true, "internatiq": false, "xinchàobạ": false, "zzzzzzzz": false,
	} {
		if got := d.startsWord(prefix); got != want {
			t.Errorf("%s: %v", prefix, got)
		}
	}
}

// TestOwnWords checks that each word of the tables is there for a reason.
func TestOwnWords(t *testing.T) {
	for plain, word := range droppedAccents() {
		if sounds, ok := readSyllable(word); !ok {
			t.Errorf("%s is no syllable", word)
		} else if got, known := readSyllable(plain); known && got == sounds {
			t.Errorf("%s is read like %s anyway", plain, word)
		}
	}
	for name, list := range map[string]wordSetOf{"onlyVietnamese": onlyVietnamese, "onlyEnglish": onlyEnglish, "alsoEnglish": alsoEnglish} {
		for word := range list {
			vi, en := builtin{}.vietnamese(word), builtin{}.english(word)
			if vi == "" || en == "" {
				t.Errorf("%s: %s is read %q and %q", name, word, vi, en)
			}
			if isCommon := englishWords().has(word); name == "alsoEnglish" && isCommon || name == "onlyVietnamese" && !isCommon {
				t.Errorf("%s: %s needs no entry", name, word)
			}
		}
	}
	for plain := range droppedAccents() {
		if onlyEnglish.has(plain) || noWords.has(plain) || flatWords()[plain] != "" {
			t.Errorf("%s is in two lists", plain)
		}
	}
	for plain, word := range flatWords() {
		if sounds, ok := readSyllable(word); !ok || sounds == (builtin{}).vietnamese(plain) {
			t.Errorf("%s is no better than %s", word, plain)
		}
	}
	before := ""
	for line := range strings.Lines(ownWordList) {
		if line[0] == '#' {
			continue
		}
		fields := strings.Split(strings.TrimSuffix(line, "\n"), "\t")
		if len(fields) != 3 || fields[0] <= before || fields[0] != toLower(fields[0]) {
			t.Errorf("odd entry %q after %q", line, before)
			continue
		}
		word, lang, reading := fields[0], fields[1], fields[2]
		before = word
		vi, en := builtin{}.readings(word)
		switch lang {
		case "vi":
			if vi == "" || len(strings.Fields(vi)) != len(strings.Fields(reading)) || en != "" {
				t.Errorf("%s: %s is read %q and %q", word, reading, vi, en)
			}
		case "en":
			if en != reading || pronounce.Encode(reading) == "" {
				t.Errorf("%s: %s is read %q and %q", word, reading, vi, en)
			}
			if sounds, _ := pronounce.LookupWith(word, ownBase); sounds == reading {
				t.Errorf("%s is read like that anyway", word)
			}
		default:
			t.Errorf("%s: odd language %q", word, lang)
		}
	}
}

// The Vietnamese words of our own are not written in sounds, and have no English forms.
func TestFormsOfOwnWords(t *testing.T) {
	d := openPipeline(t, "").open()
	for word := range ownWords() {
		for _, ending := range []string{"s", "es", "r", "er", "ers", "d", "ed", "ing", "ly", "y", "'s"} {
			if d.phonemes(word+ending) == "" {
				t.Errorf("%q has no sound", word+ending)
			}
		}
	}
}
