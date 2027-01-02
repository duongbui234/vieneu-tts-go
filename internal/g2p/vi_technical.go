package g2p

import (
	_ "embed"
	"slices"
	"strings"
)

// This file follows src/lang/vi/technical.rs: addresses of the web and of mail,
// paths, and words with a slash in between.
//
// In a Vietnamese text their separators have Vietnamese names ("gạch chéo") and
// words without accents are cut into syllables: "thongbao" is "thong bao".

// has reports whether the dictionary knows word, which must be in lower case. As
// with the other questions, a nil dictionary knows none.
func (d *Dict) has(word string) bool { return d.hasVietnamese(word) || d.hasEnglish(word) }

// hasVietnamese reports whether word has a Vietnamese reading.
func (d *Dict) hasVietnamese(word string) bool {
	if d == nil {
		return false
	}
	if phonemes, ok := d.LookupMerged(word); ok && !strings.HasPrefix(phonemes, "<en>") {
		return true
	}
	_, _, ok := d.LookupCommon(word)
	return ok
}

// hasEnglish reports whether word has an English reading.
func (d *Dict) hasEnglish(word string) bool {
	if d == nil {
		return false
	}
	if phonemes, ok := d.LookupMerged(word); ok && strings.HasPrefix(phonemes, "<en>") {
		return true
	}
	_, _, ok := d.LookupCommon(word)
	return ok
}

// markLetters marks the single letters of text as English, letters side by side as
// one. Words need no mark: G2P finds their language itself.
func markLetters(text string) string {
	words := strings.Fields(text)
	inRun := false
	for i, w := range words {
		_, n := nextRune(w, 0)
		isLetter := n == len(w)
		if isLetter && !inRun {
			words[i] = enStart + w
		}
		if !isLetter && inRun {
			words[i-1] += enEnd
		}
		inRun = isLetter
	}
	if inRun {
		words[len(words)-1] += enEnd
	}
	return strings.Join(words, " ")
}

// The starts and ends of Vietnamese syllables without accents, the longest start
// first. Syllables can also have no start ("an").
var (
	syllableStarts = append(strings.Fields("ngh ch gh gi kh ng nh ph qu th tr b c d g h k l m n p r s t v x"), "")
	syllableEnds   = setOf(`
		a ac ach ai am an ang anh ao ap at au ay
		e ec ech em en eng enh eo ep et eu
		i ia ich iec iem ien ieng iep iet ieu im in inh ip it iu
		o oa oac oach oai oan oang oanh oap oat oay oc oe oen oeo oi om on ong ooc oong op ot
		u ua uan uat uay uc ue uech uenh ui um un ung uo uoc uoi uom uon uong uot uou up ut uu
		uy uya uych uyen uyet uynh uyt uyu
		y yem yen yet yeu
	`)
)

func isPlainSyllable(s string) bool {
	return slices.ContainsFunc(syllableStarts, func(start string) bool {
		end, ok := strings.CutPrefix(s, start)
		return ok && syllableEnds.has(end)
	})
}

// fileSuffixes are read in their own way after a dot.
var fileSuffixes = setOf(`
	txt log tar gz zip rar sh py js ts cpp c h rs go java php json xml yaml yml md csv pdf doc docx
	xls xlsx ppt pptx exe dll so config ini bat jpg jpeg png gif bmp svg webp wav mp3 mp4 avi mkv
	html css sql db iso apk
`)

// Common English words, common syllables without accents, and pairs of syllables that
// often follow each other, by the first one. sea-g2p has other lists for that, from
// sources that do not allow every use; testdata/wordlists.py makes these. NOTICE has the
// terms of their sources.
var (
	//go:embed data/en_top_words.txt
	englishWordList string
	//go:embed data/vi_top_syllables.txt
	topSyllableList string
	//go:embed data/vi_bigrams.txt
	syllablePairList string

	englishWords = onFirstUse(func() wordSetOf { return setOf(englishWordList) })
	// longestEnglish is the length of the longest one.
	longestEnglish = onFirstUse(func() int {
		n := 0
		for w := range englishWords() {
			n = max(n, len(w))
		}
		return n
	})
	topSyllables = onFirstUse(func() wordSetOf { return setOf(topSyllableList) })
	// The second syllables have a space on both sides.
	syllablePairs = onFirstUse(func() map[string]string {
		pairs := map[string]string{}
		for line := range strings.Lines(syllablePairList) {
			first, seconds, _ := strings.Cut(line, ":")
			pairs[first] = strings.TrimSuffix(seconds, "\n") + " "
		}
		return pairs
	})
)

// A piece of a word without accents.
type piece struct {
	text       string
	isSyllable bool // a Vietnamese one
}

// A split is a way to cut the start of a word into pieces. It is the last piece and
// the split before that.
type split struct {
	before  *split
	last    piece
	pieces  int
	foreign int // pieces without a vowel, which will be spelled
	letters int // and how many letters they have
	score   int // how common the syllables are
}

// isBetter prefers, in this order: little to spell, few pieces, common syllables, a
// long last piece.
func (s *split) isBetter(other *split) bool {
	switch {
	case s.foreign != other.foreign:
		return s.foreign < other.foreign
	case s.letters != other.letters:
		return s.letters < other.letters
	case s.pieces != other.pieces:
		return s.pieces < other.pieces
	case s.score != other.score:
		return s.score > other.score
	}
	for a, b := s, other; a.before != nil && a != b; a, b = a.before, b.before {
		// Upstream keeps the lengths in a byte.
		if m, n := min(len(a.last.text), 255), min(len(b.last.text), 255); m != n {
			return m > n
		}
	}
	return false
}

func isVowel(r rune) bool { return strings.ContainsRune("aeiou", r) }

// maxSplit is the longest word that is split. The time grows with its square.
const maxSplit = 1000

// splitSyllables cuts word, in lower-case ASCII, into syllables, common English
// words and runs without a vowel: "blogcongnghe" is "blog cong nghe". It returns nil
// if that does not work out or gives no syllable at all.
func (d *Dict) splitSyllables(word string) []piece {
	if len(word) > maxSplit {
		return nil
	}
	best := make([]*split, len(word)+1) // for each length
	best[0] = &split{}
	consonants := 0 // where the run without a vowel starts that ends at end
	for end := 1; end <= len(word); end++ {
		if isVowel(rune(word[end-1])) {
			consonants = end
		}
		var found split
		consider := func(s split, text string, isSyllable bool) {
			s.last, s.pieces = piece{text, isSyllable}, s.pieces+1
			if found.before == nil || s.isBetter(&found) {
				found = s
			}
		}
		for start := max(0, min(consonants, end-longestEnglish())); start < end; start++ {
			base, text := best[start], word[start:end]
			if base == nil {
				continue
			}
			next := *base
			next.before = base
			if len(text) <= 7 && isPlainSyllable(text) {
				s := next
				s.score += d.syllableScore(text)
				if base.last.isSyllable && strings.Contains(syllablePairs()[base.last.text], " "+text+" ") {
					s.score += 3
				}
				consider(s, text, true)
			}
			if len(text) >= 3 && len(text) <= longestEnglish() && englishWords().has(text) {
				consider(next, text, false)
			}
			// Two such runs side by side would never beat one.
			if len(text) >= 3 && start >= consonants && (base.before == nil || base.foreign == base.before.foreign) {
				next.foreign++
				next.letters += len(text)
				consider(next, text, false)
			}
		}
		if found.before != nil {
			best[end] = &found
		}
	}
	var pieces []piece
	isVietnamese := false
	for s := best[len(word)]; s != nil && s.before != nil; s = s.before {
		pieces = append(pieces, s.last)
		isVietnamese = isVietnamese || s.last.isSyllable
	}
	if !isVietnamese {
		return nil
	}
	slices.Reverse(pieces)
	return pieces
}

// syllableScore tells how Vietnamese a syllable without accents is.
func (d *Dict) syllableScore(s string) int {
	if strings.HasPrefix(s, "nge") || strings.HasPrefix(s, "ngi") {
		return -1 // it would be "nghe" and "nghi": "kan gen", not "ka ngen"
	}
	if topSyllables().has(s) {
		return 2
	}
	if d.hasVietnamese(s) {
		return 1
	}
	return 0
}

// readPlainWord reads a word in lower-case letters without accents.
func (d *Dict) readPlainWord(word string) string {
	if len(word) == 1 || !strings.ContainsAny(word, "aeiouy") {
		return nameLetters(word)
	}
	if d.has(word) {
		return word
	}
	var parts []string
	for _, p := range d.splitSyllables(word) {
		if !p.isSyllable && !strings.ContainsFunc(p.text, isVowel) {
			p.text = nameLetters(p.text)
		}
		parts = append(parts, p.text)
	}
	if parts == nil {
		return word // G2P makes the best of it
	}
	return strings.Join(parts, " ")
}

// readMailWord reads letters of a mail address.
func (s sentence) readMailWord(word string) string {
	word = toLower(word)
	if !s.vietnamese {
		return markLetters(word)
	}
	return s.dict.readPlainWord(word)
}

// readPathWord reads letters of a path or of a web address.
func (s sentence) readPathWord(word string, afterDot bool) string {
	lower := toLower(word)
	isCaps := all(word, isUpper) && len(word) <= 4
	switch {
	case !s.vietnamese && (isCaps || len(word) <= 2):
		return markLetters(spaceOut(lower))
	case !s.vietnamese:
		return markLetters(lower)
	case afterDot && fileSuffixes.has(lower):
		if strings.ContainsFunc(lower, isVowel) {
			return lower
		}
		return nameLetters(lower)
	case isCaps:
		return nameLetters(lower)
	}
	// "CanHoMau" shows its syllables. The dictionary has "canhan", so it is not asked
	// first.
	if lower != word && strings.ContainsFunc(word, isASCIILower) {
		parts := splitAtCapitals(word)
		isOther := func(s string) bool { return !isPlainSyllable(s) }
		if len(parts) > 1 && !slices.ContainsFunc(parts, isOther) {
			return strings.Join(parts, " ")
		}
	}
	return s.dict.readPlainWord(lower)
}

// splitAtCapitals cuts word before each capital and lowers it.
func splitAtCapitals(word string) []string {
	var parts []string
	start := 0
	for i := 1; i <= len(word); i++ {
		if i == len(word) || word[i] <= 'Z' {
			parts = append(parts, toLower(word[start:i]))
			start = i
		}
	}
	return parts
}

// nameLetters reads word letter by letter and keeps what is no letter.
func nameLetters(word string) string {
	parts := strings.Split(word, "")
	for i, r := range parts {
		parts[i] = letterOr(toLower(r))
	}
	return strings.Join(parts, " ")
}

// readCharacters is nameLetters, but digits are read too.
func readCharacters(word string) string {
	parts := strings.Split(word, "")
	for i, r := range parts {
		if isDigit(rune(r[0])) {
			parts[i] = digitNames[r[0]-'0']
		} else {
			parts[i] = letterOr(toLower(r))
		}
	}
	return strings.Join(parts, " ")
}

var (
	// Addresses, network and Windows and Unix paths, files, "a.b.c" and the like, and
	// IPv6.
	reTechnical = lazy(`(?ix)
    \b(?:https?|ftp)://[\p{L}0-9.\-_~:/?#\[\]@!$&\'()*+,;=]+\b
    |
    \b(?:www\.)[\p{L}0-9.\-_~:/?#\[\]@!$&\'()*+,;=]+\b
    |
    \b[A-Za-z0-9.\-]+(?:\.com|\.vn|\.net|\.org|\.gov|\.edu|\.io|\.biz|\.info|\.dev|\.shop|\.app|\.tech|\.studio|\.online|\.store|\.ai|\.ly|\.me|\.gle|\.cc|\.co|\.tv|\.xyz|\.site|\.link|\.page|\.blog|\.news|\.pro)(?:[/?#][\p{L}0-9.\-_~:/?#\[\]@!$&\'()*+,;=]*)?\b
    |
    (?<![\w\\])\\\\[a-zA-Z0-9._\-]+(?:\\[\p{L}0-9._\-]+)*\\?
    |
    (?<![\w\\])\\[a-zA-Z0-9._\-]+(?:\\[\p{L}0-9._\-]+)+\\?
    |
    (?<!\w)/[a-zA-Z0-9._\-/]{2,}\b
    |
    \b[a-zA-Z]:\\[a-zA-Z0-9._\\\-]+\b
    |
    \b[a-zA-Z0-9._\-]+\.(?:txt|log|tar|gz|zip|sh|py|js|cpp|h|json|xml|yaml|yml|md|csv|pdf|docx|xlsx|exe|dll|so|config)\b
    |
    \b[a-zA-Z][a-zA-Z0-9]*(?:[._\-][a-zA-Z0-9]+){2,}\b
    |
    \b[a-fA-F0-9]{1,4}(?::[a-fA-F0-9]{1,4}){3,7}\b
    `)
	reMail      = lazy(`(?i)\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b`)
	reSubTokens = lazy(`[a-zA-Z]+|\d+`)
)

// What separates the parts of a path and of a mail address.
const (
	pathSeparators = `./:?&=_-\#@`
	mailSeparators = `._-+`
)

// separatorNames are in English, in Vietnamese, and for a text that is neither.
var separatorNames = map[string][3]string{
	".": {"dot", "chấm", "chấm"},
	"/": {"slash", "gạch chéo", "gạch"},
	`\`: {"slash", "gạch chéo", "gạch"},
	"-": {"dash", "gạch nối", "gạch ngang"},
	"_": {"underscore", "gạch dưới", "gạch dưới"},
	":": {"colon", "hai chấm", "hai chấm"},
	"?": {"question mark", "hỏi chấm", "hỏi chấm"},
	"&": {"and", "và", "và"},
	"=": {"equals", "bằng", "bằng"},
	"#": {"hash", "thăng", "thăng"},
	"@": {"at", "a còng", "a còng"},
	"+": {"plus", "cộng", "cộng"},
}

func (s sentence) separatorName(separator string) string {
	names := separatorNames[separator]
	switch {
	case s.english:
		return names[0]
	case s.vietnamese:
		return names[1]
	}
	return names[2]
}

// splitAround cuts text at each of separators, which stay as parts of their own.
func splitAround(text, separators string) []string {
	var parts []string
	for text != "" {
		i := strings.IndexAny(text, separators)
		switch i {
		case 0:
			i = 1
		case -1:
			i = len(text)
		}
		parts = append(parts, text[:i])
		text = text[i:]
	}
	return parts
}

// nextPart returns where the first one of parts from i on is that is not in skip.
func nextPart(parts []string, i int, skip string) int {
	for i < len(parts) && strings.Contains(skip, parts[i]) {
		i++
	}
	return i
}

// suffixName returns how parts[i], after a dot, is read if it is "com", "vn" and so on.
// An English text has no such names.
func (s sentence) suffixName(parts []string, i int) string {
	if s.english || i >= len(parts) {
		return ""
	}
	return domainSuffixes[toLower(parts[i])]
}

// readTechnical reads the addresses and paths in text.
func (s sentence) readTechnical(text string) string {
	return reTechnical().replaceAllFunc(text, func(c *captures) string {
		rest := c.text(0)
		var out []string
		if protocol, address, ok := strings.Cut(rest, "://"); ok {
			rest = address
			lower := toLower(protocol)
			switch {
			case s.vietnamese:
				out = append(out, nameLetters(lower), "hai chấm gạch chéo gạch chéo")
			case len(protocol) <= 3 || len(protocol) <= 4 && all(protocol, isUpper):
				out = append(out, markLetters(spaceOut(lower)))
			default:
				out = append(out, markLetters(lower))
			}
			if s.english {
				out = append(out, "colon slash slash")
			}
		} else if rest[0] == '/' {
			out = append(out, s.separatorName("/"))
			rest = rest[1:]
		}
		parts := splitAround(rest, pathSeparators)
		next := 0 // the last part looked up as a suffix; each dot of "a...b" finds the "b"
		for i := 0; i < len(parts); i++ {
			part := parts[i]
			if !strings.Contains(pathSeparators, part) {
				out = append(out, s.readPathPart(part, i > 0 && parts[i-1] == "."))
				continue
			}
			out = append(out, s.separatorName(part))
			if part == "." {
				if n := nextPart(parts, max(next, i+1), `./:?&=_-\`); n != next {
					next = n
					if name := s.suffixName(parts, n); name != "" {
						out = append(out, name)
						i = n
					}
				}
			}
		}
		return strings.TrimSpace(strings.ReplaceAll(strings.Join(out, " "), "  ", " "))
	})
}

// readPathPart reads what is between two separators.
func (s sentence) readPathPart(part string, afterDot bool) string {
	lower := toLower(part)
	if strings.ContainsFunc(part, func(r rune) bool { return isNotASCII(r) && isAlphabetic(r) }) {
		return lower
	}
	if name, ok := domainSuffixes[lower]; ok && !s.english {
		return name
	}
	if !all(part, isASCIIAlphanumeric) {
		return readCharacters(lower)
	}
	tokens := reSubTokens().findAll(part)
	for i, token := range tokens {
		switch {
		case !isDigit(rune(token[0])):
			tokens[i] = s.readPathWord(token, afterDot)
		case s.english:
			tokens[i] = readEnglishDigits(token)
		default:
			tokens[i] = readDigits(token)
		}
	}
	return strings.Join(tokens, " ")
}

// readMails reads the mail addresses in text.
func (s sentence) readMails(text string) string {
	return reMail().replaceAllFunc(text, func(c *captures) string {
		user, domain, _ := strings.Cut(c.text(0), "@")
		domainName := emailDomains[toLower(domain)]
		if domainName == "" || s.english {
			domainName = s.readMailPart(domain, true)
		}
		out := s.readMailPart(user, false) + " " + s.separatorName("@") + " " + domainName
		return strings.TrimSpace(strings.ReplaceAll(out, "  ", " "))
	})
}

// readMailPart reads what is before or after the "@".
func (s sentence) readMailPart(text string, isDomain bool) string {
	var out []string
	parts := splitAround(text, mailSeparators)
	next := 0 // as in readTechnical
	for i := 0; i < len(parts); i++ {
		part := parts[i]
		if !strings.Contains(mailSeparators, part) {
			out = append(out, s.readMailSegment(part))
			continue
		}
		out = append(out, s.separatorName(part))
		if part == "." && isDomain {
			if n := nextPart(parts, max(next, i+1), mailSeparators); n != next {
				next = n
				if name := s.suffixName(parts, n); name != "" {
					out = append(out, name)
					i = n
				}
			}
		}
	}
	return strings.Join(out, " ")
}

func (s sentence) readMailSegment(segment string) string {
	if !all(segment, isASCIIAlphanumeric) {
		return readCharacters(toLower(segment))
	}
	tokens := reSubTokens().findAll(segment)
	for i, token := range tokens {
		switch {
		case !isDigit(rune(token[0])):
			tokens[i] = s.readMailWord(token)
		case s.english:
			tokens[i] = readEnglishNumber(token)
		default:
			tokens[i] = readNumber(token)
		}
	}
	return strings.Join(tokens, " ")
}

var (
	reWordSlash  = lazy(`\p{L}+(?:/\p{L}+)+`)
	reMinusSlash = lazy(`(?:=|\s)-((\d+)/(\d+))`)
	// "225/45R17".
	reSlashAlnum  = lazy(`(?<![a-zA-Z\d,.])(\d+)/(\d+[a-zA-Z][a-zA-Z0-9]*)`)
	reSlashNumber = lazy(`(?<![a-zA-Z\d,.])(\d+)/(\d+)(?![\d,.])`)
)

// alternativeWords offer a choice when a slash joins them. Others make a ratio or a
// rate: "nợ/vốn".
var alternativeWords = setOf(`
	anh chị em ông bà cô chú bác cậu mợ dì thím cháu con bố mẹ ba má cha bạn thầy vợ chồng nội ngoại
	nam nữ trai gái và hoặc hay có không đúng sai được chưa rồi
	and or yes no he she his her him
`)

// dropChoiceSlashes writes "anh/chị" as "anh chị".
func dropChoiceSlashes(text string) string {
	// Next to these it is part of something longer: "x/y/2".
	isGlue := func(r rune) bool { return isDigit(r) || r == '/' || r == '.' || r == '_' }
	return reWordSlash().replaceAllFunc(text, func(c *captures) string {
		before, _ := lastRune(c.before(), c.start(0))
		after, _ := nextRune(c.after(), 0)
		words := strings.Split(c.text(0), "/")
		isOther := func(w string) bool { return !alternativeWords.has(toLower(w)) }
		if isGlue(before) || isGlue(after) || slices.ContainsFunc(words, isOther) {
			return c.text(0)
		}
		return strings.Join(words, " ")
	})
}

// expandSlashes reads the slashes between words and between numbers.
func expandSlashes(text string) string {
	if !strings.Contains(text, "/") {
		return text
	}
	text = dropChoiceSlashes(text)
	text = reMinusSlash().replaceAllFunc(text, func(c *captures) string {
		if c.text(0)[0] == '=' {
			return "= âm " + c.text(1)
		}
		return " âm " + c.text(1)
	})
	text = reSlashAlnum().replaceAllFunc(text, func(c *captures) string {
		tokens := reSubTokens().findAll(c.text(2))
		for i, token := range tokens {
			if all(token, isDigit) {
				tokens[i] = readNumber(token)
			} else {
				tokens[i] = nameLetters(token)
			}
		}
		return readNumber(c.text(1)) + " trên " + strings.Join(tokens, " ")
	})
	return reSlashNumber().replaceAllFunc(text, func(c *captures) string {
		return readNumber(c.text(1)) + " trên " + readNumber(c.text(2))
	})
}
