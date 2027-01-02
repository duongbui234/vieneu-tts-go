package g2p

import (
	_ "embed"
	"fmt"
	"slices"
	"strings"

	"github.com/duongbui234/vieneu-tts-go/internal/g2p/pronounce"
)

// A lexicon knows how words sound, which it takes in lower case.
type lexicon interface {
	// LookupMerged returns the sounds of a word with one reading. An English one has <en>
	// before it.
	LookupMerged(word string) (phonemes string, ok bool)
	// LookupCommon returns the Vietnamese and the English sounds of a word of both languages.
	LookupCommon(word string) (vi, en string, ok bool)
	// startsWord reports whether a word may start with prefix. It can say yes for nothing.
	startsWord(prefix string) bool
}

// Dict is a dictionary: the one of this package, or a file of sea-g2p. It is safe for
// concurrent use, except Close.
type Dict struct{ lexicon }

// OpenDict reads the dictionary of sea-g2p at path. Without a path it returns that of this
// package, which needs no file.
func OpenDict(path string) (*Dict, error) {
	if path == "" {
		return &Dict{builtin{}}, nil
	}
	f, err := readSeap(path)
	if err != nil {
		return nil, fmt.Errorf("g2p: dictionary %s: %w", path, err)
	}
	return &Dict{f}, nil
}

// Close lets go of the file. The dictionary is empty after that.
func (d *Dict) Close() error {
	d.lexicon = &seapLexicon{}
	return nil
}

// builtin is the dictionary of this package. Vietnamese words are read by rule, English
// ones by package pronounce, and a few by the tables below.
type builtin struct{}

func (b builtin) LookupMerged(word string) (phonemes string, ok bool) {
	switch vi, en := b.readings(word); {
	case vi != "" && en == "":
		return vi, true
	case vi == "" && en != "":
		return "<en>" + en, true
	}
	return "", false
}

func (b builtin) LookupCommon(word string) (vi, en string, ok bool) {
	vi, en = b.readings(word)
	if vi == "" || en == "" {
		return "", "", false
	}
	return vi, en, true
}

func (builtin) startsWord(prefix string) bool {
	return len([]rune(prefix)) <= len("nghieng") || pronounce.StartsWord(prefix)
}

// readings returns how word is read in each language, or "" if it is no word of that.
//
// Many words can be in both languages by their letters. Those which are common in English
// are in both here, and the others are Vietnamese: "trang" is only a surname in English.
func (b builtin) readings(word string) (vi, en string) {
	if names, ok := letterSounds()[word]; ok {
		return names[0], names[1]
	}
	if own, ok := ownWords()[word]; ok && own.lang == vietnamese {
		return readSyllables(own.reading), ""
	}
	if onlyEnglish.has(word) {
		return "", b.english(word)
	}
	vi = b.vietnamese(word)
	if vi == "" && isForeign(word) {
		return "", b.english(asciiLetters(word)) // "Beyoncé"
	}
	if vi != "" && (!isASCII(word) || onlyVietnamese.has(word) || !englishWords().has(word) && !alsoEnglish.has(word)) {
		return vi, ""
	}
	return vi, b.english(word)
}

// vietnamese reads a word that can be a Vietnamese syllable.
func (builtin) vietnamese(word string) string {
	if accented, ok := droppedAccents()[word]; ok {
		word = accented
	} else if isASCII(word) && !isSpelledLikeVietnamese(word) || noWords.has(word) {
		return ""
	}
	sounds, ok := readSyllable(word)
	if !ok && strings.ContainsAny(word, vietnameseLetters) {
		sounds, _ = readFunSyllable(word)
	}
	return sounds
}

func (builtin) english(word string) string {
	if own, ok := ownWords()[word]; ok {
		return own.reading
	}
	if !strings.ContainsAny(word, vowelLetters) {
		return readAbbreviation(word)
	}
	sounds, _ := pronounce.LookupWith(word, ownBase)
	return sounds
}

// ownBase is for the forms of our own words: "youtubers".
func ownBase(word string) (phonemes string, ok bool) {
	own, ok := ownWords()[word]
	return own.reading, ok && own.lang == english
}

// addAccents reads some words as with the accents that they lack, if the text is typed without
// accents.
func (builtin) addAccents(tokens []token) {
	isFlat := func(t token) bool { return flatWords()[toLower(t.text)] != "" && !t.marked }
	if !slices.ContainsFunc(tokens, isFlat) {
		return
	}
	hasAccent := slices.ContainsFunc(tokens, func(t token) bool { return t.lang != noLanguage && !isASCII(t.text) })
	if hasAccent && !slices.ContainsFunc(tokens, func(t token) bool {
		return t.lang == vietnamese && droppedAccents()[toLower(t.text)] != "" // "khong"
	}) {
		return
	}
	for i := range tokens {
		t := &tokens[i]
		if !isFlat(*t) {
			continue
		}
		t.vi, _ = readSyllable(flatWords()[toLower(t.text)])
		if t.lang == english {
			t.lang = shared
		} else if t.lang == vietnamese {
			t.en = t.vi
		}
	}
}

// readAbbreviation says the names of the letters, the last one the loudest: "tp", "hcm". There
// is no answer for a word that is too long for that.
func readAbbreviation(word string) string {
	if len(word) > 5 || !all(word, isASCIILower) {
		return ""
	}
	var b strings.Builder
	for i := range len(word) {
		name := letterSounds()[word[i:i+1]][1]
		if i < len(word)-1 {
			name = strings.Replace(name, "ˈ", "ˌ", 1)
		}
		b.WriteString(name)
	}
	return b.String()
}

// readSyllables reads Vietnamese syllables with spaces in between.
func readSyllables(text string) string {
	var out []string
	for syllable := range strings.FieldsSeq(text) {
		sounds, _ := readSyllable(syllable)
		out = append(out, sounds)
	}
	return strings.Join(out, " ")
}

// isSpelledLikeVietnamese is for words without accents: "kong", "gen" and "byt" would be
// "cong", "ghen" and "bit".
func isSpelledLikeVietnamese(word string) bool {
	if i := strings.IndexByte(word, 'y'); 0 < i && i < len(word)-1 && !isVowelLetter(word[i-1]) {
		return false
	}
	isFront := func(s string) bool { return s != "" && strings.IndexByte("eiy", s[0]) >= 0 }
	for _, start := range []string{"ngh", "gh", "k"} {
		if rest, ok := strings.CutPrefix(word, start); ok {
			return isFront(rest) || start == "k" && strings.HasPrefix(rest, "h")
		}
	}
	for _, start := range []string{"gi", "ng", "c", "g"} {
		if rest, ok := strings.CutPrefix(word, start); ok {
			return start == "gi" || !isFront(rest)
		}
	}
	return true
}

// An ownWord has Vietnamese syllables or English sounds for its reading.
type ownWord struct {
	lang    language
	reading string
}

// withoutAccents makes "duoc" of "được".
func withoutAccents(word string) string {
	var b strings.Builder
	for _, r := range word {
		if r == 'đ' {
			r = 'd'
		}
		b.WriteRune(decompose(nil, r)[0])
	}
	return b.String()
}

var (
	// droppedAccents has the words that nobody writes without an accent if they can write
	// one. Each stands for its most common accented form in texts from the web: "khong" is
	// "không".
	droppedAccents = onFirstUse(func() map[string]string {
		words := map[string]string{}
		for _, word := range strings.Fields(droppedAccentList) {
			words[withoutAccents(word)] = word
		}
		return words
	})
	//go:embed data/vi_dropped_accents.txt
	droppedAccentList string

	// flatWords are like droppedAccents, but are words without an accent too, as "toi" in "toi
	// mạng". So they only count in a text that is typed without accents.
	flatWords = onFirstUse(func() map[string]string {
		words := map[string]string{}
		for _, word := range strings.Fields("càng chém đọc đùi giờ hơn loại muốn ngoài nữa ơn tên thêm thơm tôi") {
			words[withoutAccents(word)] = word
		}
		return words
	})

	// ownWords are words that CMUdict lacks, or has with another sound.
	ownWords = onFirstUse(func() map[string]ownWord {
		words := map[string]ownWord{}
		for line := range strings.Lines(ownWordList) {
			if line[0] == '#' {
				continue
			}
			word, entry, _ := strings.Cut(strings.TrimSuffix(line, "\n"), "\t")
			if lang, reading, _ := strings.Cut(entry, "\t"); lang == "vi" {
				words[word] = ownWord{vietnamese, reading}
			} else {
				words[word] = ownWord{english, reading}
			}
		}
		return words
	})
	//go:embed data/own_words.tsv
	ownWordList string

	// letterSounds are the names of the letters in both languages. Those that English does
	// not have are in Vietnamese only.
	letterSounds = onFirstUse(func() map[string][2]string {
		sounds := map[string][2]string{}
		for _, l := range [][3]string{
			{"a", "a", "ˈeɪ"}, {"b", "bê", "bˈiː"}, {"c", "xê", "sˈiː"}, {"d", "đê", "dˈiː"}, {"e", "e", "ˈiː"}, {"f", "ép", "ˈɛf"},
			{"g", "gờ", "dʒˈiː"}, {"h", "hát", "ˈeɪtʃ"}, {"i", "i", "ˈaɪ"}, {"j", "gi", "dʒˈeɪ"}, {"k", "ca", "kˈeɪ"}, {"l", "lờ", "ˈɛl"},
			{"m", "mờ", "ˈɛm"}, {"n", "nờ", "ˈɛn"}, {"o", "o", "ˈoʊ"}, {"p", "pê", "pˈiː"}, {"q", "quy", "kjˈuː"}, {"r", "rờ", "ˈɑːɹ"},
			{"s", "ét", "ˈɛs"}, {"t", "tê", "tˈiː"}, {"u", "u", "jˈuː"}, {"v", "vê", "vˈiː"}, {"w", "vê kép", "dˈʌbəljˌuː"},
			{"x", "ích", "ˈɛks"}, {"y", "y", "wˈaɪ"}, {"z", "dét", "zˈiː"},
			{"ă", "á", ""}, {"â", "ớ", ""}, {"đ", "đê", ""},
		} {
			sounds[l[0]] = [2]string{readSyllables(l[1]), l[2]}
		}
		return sounds
	})

	// onlyVietnamese are words that are common in both languages, but hardly ever English in
	// a Vietnamese text.
	onlyVietnamese = setOf(`ai cam chi con dung em ha ham hang hay hen ho hung lan ma mien mu nay qua quay rang run rung sung
		tang thong tin vi viet xi`)
	// onlyEnglish are words that can be Vietnamese by their letters, but hardly ever are.
	onlyEnglish = setOf(`bit boa boat bot buy by chat coach coat cut dec doc doe git goat gum guy hit hot ip loam mac map
		min moan moat nec pac pam pang pay pen peng pep poach poet pom pon pop pun pung pup put quip rap rec
		rep rich roach roam roe sec sip top trim trip try vip`)
	// noWords are no words of any language here, though they can be Vietnamese by their
	// letters. In capitals they stand for other words.
	noWords = setOf(`boe looc poe puc ue voa`)
	// alsoEnglish are not common in English, but common in names of things.
	alsoEnglish = setOf(`ac ap bach ben de eng et le leo mit nat neo op pong ret roc sep tec un vin`)
)
