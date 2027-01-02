package g2p

import (
	"regexp"
	"strings"
	"testing"
)

func TestReadSyllable(t *testing.T) {
	for word, want := range map[string]string{
		// every kind of start, of vowel and of end
		"ba": "bˈaː", "chạy": "tʃˈa6j", "trăm": "tʃˈam", "đủ": "ɗˈu4", "nghiêng": "ŋˈiɛŋ", "ghế": "ɣˈeɜ", "nhanh": "ɲˈe-ɲ",
		"khách": "xˈe-ɜc", "phở": "fˈəː4", "thuế": "twˈeɜ", "xưa": "sˈyə", "rượu": "ɹˈyə6w", "cây": "kˈəɪ", "mấy": "mˈəɪɜ",
		"khuya": "xwˈiə", "khuỷu": "xwˈi4w", "tuyệt": "t̪wˈiɛ6t̪", "hoặc": "hwˌa6c", "học": "hˈɔ6k", "ốc": "ˈoɜk", "xoong": "sˈɔŋ",
		"xoóc": "swˈɔɜk", "yêu": "ˈiɛw", "ý": "ˈiɜ", "ưu": "ˈiw", "uống": "ˈuəɜŋ", "oẳn": "wˈa4n", "ngoáy": "ŋwˈaɜj",
		// no tone is written after these two vowels only
		"câu": "kˈə1w", "kêu": "kˈe1w", "cầu": "kˈə2w", "siêu": "sˈiɛw",
		// "gi" and "qu" share a letter with what follows
		"gì": "zˈi2", "giá": "zˈaːɜ", "gìn": "zˈi2n", "giêng": "zˈiɛ1ŋ", "giếng": "zˈiɛɜŋ", "giết": "zˈiɛɜt̪", "giê": "zˈe", "giữ": "zˈy5", "giuộc": "zˈuə6c",
		"quả": "kwˈaː4", "quý": "kwˈiɜ", "quốc": "kˈuəɜc", "quýnh": "kwˈiɜɲ", "quỷu": "kwˈi4w", "quyết": "kwˈiɛɜt̪", "quơ": "kwˈəː",
		// the tone sign on either vowel, and where nobody should put it
		"hoạ": "hwˈaː6", "họa": "hwˈaː6", "thuý": "twˈiɜ", "thúy": "twˈiɜ", "qúa": "kwˈaːɜ", "gìa": "zˈaː2", "gíup": "zˈuɜp",
		// words that hardly anybody stresses
		"của": "kˌuə4", "không": "xˌoŋ", "được": "ɗˌyə6c",
		// A stop needs a rising or a falling tone. Without a sign it is the rising one.
		"đăk": "ɗˈaɜc", "đắk": "ɗˈaɜc", "xôp": "sˈoɜp", "net": "nˈɛɜt̪",
	} {
		if got, ok := readSyllable(word); !ok || got != want {
			t.Errorf("%s: %q %v, want %q", word, got, ok, want)
		}
	}
	for _, word := range []string{
		"", "xyz", "b", "đ", "ng", "Ba", "ba1", "krông", "zê", "axít", "thương2",
		"uang", "huân'", "tât́", "hoạt̃", // no such vowels, or two tones
		"càp", "tỏc", "sãch", // no such tone before a stop
		"quoa", "qú", "giia", "nghịchh", strings.Repeat("a", 100),
	} {
		if got, ok := readSyllable(word); ok {
			t.Errorf("%q is read %q", word, got)
		}
	}
}

func TestReadBorrowed(t *testing.T) {
	for word, want := range map[string]string{
		"nitơ": "nˈi t̪ˈəː", "phaolô": "fˈaːw lˈo", "lênin": "lˈe nˈin", "iốt": "ˈi ˈoɜt̪", "patê": "pˈaː t̪ˈe", "côngtenơ": "kˈoŋ t̪ˈɛ nˈəː",
		"bazơ": "bˈaː zˈəː", "phốtpho": "fˈoɜt̪ fˈɔ", "galăng": "ɣˈaː lˈaŋ", "đalai": "ɗˈaː lˈaːj", "xinchàobạn": "sˈin tʃˈaː2w bˈaː6n",
		// French and Spanish words have the same signs on their vowels.
		"josé": "", "médoc": "", "café": "", "hélène": "",
		"prôtêin": "", "xinchao": "", "": "", "đ": "", "ô": "", "àở": "",
	} {
		if got, ok := readBorrowed(word); ok != (want != "") || got != want {
			t.Errorf("%s: %q %v, want %q", word, got, ok, want)
		}
	}
}

// reSyllable is for what is spelled like a syllable, without its tone sign.
var reSyllable = regexp.MustCompile(`^[bcdđghklmnpqrstvx]*[aăâeêioôơuưy]+(?:c|ch|m|n|ng|nh|p|t)?$`)

// TestSyllablesAgainstSea compares how the rules and sea_g2p.bin read syllables. Those that
// differ are in testdata/vi_dict_differences.tsv, and no others.
func TestSyllablesAgainstSea(t *testing.T) {
	why := map[string]string{}
	for _, row := range readTable(t, "vi_dict_differences.tsv", "why", "syllables") {
		for word := range strings.FieldsSeq(row[1]) {
			if why[word] != "" {
				t.Errorf("%s is there twice", word)
			}
			why[word] = row[0]
		}
	}
	sea := openPipeline(t, realDictPath(t)).dict.lexicon.(*seapLexicon)
	own := ownDict(t)
	syllables := 0
	for _, table := range []struct {
		rows string
		size int
	}{{sea.merged, mergedRow}, {sea.common, commonRow}} {
		for i := 0; i < len(table.rows); i += table.size {
			row := table.rows[i : i+table.size]
			word, theirs := sea.text(row, 0), sea.value(row, 4)
			if strings.HasPrefix(theirs, "<en>") {
				continue
			}
			plain, _, _ := splitTone(word)
			_, isSyllable := readSyllable(word)
			if !isSyllable && (isASCII(word) || !reSyllable.MatchString(plain)) {
				continue // from another language
			}
			syllables++
			ours, ok := own.lookup(word, vietnamese)
			if differs := !ok || ours != theirs; differs != (why[word] != "") {
				t.Errorf("%s is read %q, and in sea_g2p.bin %q: %q", word, ours, theirs, why[word])
			}
			delete(why, word)
		}
	}
	for word := range why {
		t.Errorf("sea_g2p.bin does not have %s", word)
	}
	if syllables < 18_000 {
		t.Errorf("only %d syllables", syllables)
	}
}
