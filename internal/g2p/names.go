package g2p

import (
	"cmp"
	"slices"
	"strings"

	"github.com/duongbui234/vieneu-tts-go/internal/g2p/pronounce"
)

// This file reads words without Vietnamese accents that the dictionary does not have.
// Upstream cuts all of them into words that it has, so that it says "yum" and "eno" for
// "yumeno". Here that is done only if the parts make sense, and the others are read by
// what package pronounce knows of English words and of names.

// maxName is the longest word that is taken for a name. Longer ones are texts without
// spaces.
const maxName = 40

// readName reads a word in lower case. It gives up on one that has to be spelled, or has
// letters of other alphabets.
func (d *Dict) readName(word string) (phonemes string, ok bool) {
	word = asciiLetters(word)
	if len(word) > maxName || !strings.ContainsAny(word, vowelLetters) {
		return "", false
	}
	if !hasRoomForApostrophe(word) {
		return d.readAroundApostrophe(word)
	}
	if phonemes, ok := pronounce.Lookup(word); ok {
		return phonemes, true
	}
	if rest, found := strings.CutPrefix(word, "dz"); found && isPlainSyllable("d"+rest) {
		// "Dzung" is how people write "Dũng" that fear to be read as "Đũng".
		return readSyllable("d" + rest)
	}
	if phonemes, ok := pronounce.ReadLatin(word); ok {
		return phonemes, true
	}
	if phonemes, ok := d.readAfterApostrophe(word); ok {
		return phonemes, true
	}
	if isAbbreviation(word) {
		return readAbbreviation(word), true
	}
	if parts := d.englishParts(word); parts != nil {
		return d.readParts(parts, english), true
	}
	if phonemes, ok := d.readFullName(word); ok {
		return phonemes, true
	}
	if parts := d.vietnameseParts(word); parts != nil {
		return d.readParts(parts, vietnamese), true
	}
	start, ending, isBrand := cutBrand(word)
	// "ticwatch", but not "recaptures" or "sodomain"
	for n := 3; n <= len(word)-5 && !isBrand; n++ {
		if englishWords().has(word[n:]) && d.canRead(word[n:]) && !noLastParts.has(word[n:]) {
			return d.readPart(word[:n]) + " " + d.readParts([]string{word[n:]}, english), true
		}
	}
	if phonemes, ok := d.readMixed(word); ok {
		return phonemes, true
	}
	if phonemes, ok := pronounce.ReadPinyin(word); ok {
		return phonemes, true
	}
	if isBrand {
		return d.readPart(start) + " " + d.readParts([]string{ending}, english), true
	}
	for _, start := range brandStarts {
		if rest, found := strings.CutPrefix(word, start); found && len(rest) > 2 {
			return d.readParts([]string{start}, english) + " " + d.readPart(rest), true
		}
	}
	if rest := word[1:]; word[0] == 'e' && len(rest) > 3 && englishWords().has(rest) { // "ebike"
		return d.readParts([]string{"e", rest}, english), true
	}
	if phonemes, ok := pronounce.ReadOpen(word); ok {
		return phonemes, true
	}
	if n := lettersBefore(word); n > 0 {
		return d.readPart(word[:n]) + " " + d.readPart(word[n:]), true
	}
	return pronounce.Guess(word)
}

// isAbbreviation reports whether a short word is one that nobody can say, such as "kva" or
// "etf".
func isAbbreviation(word string) bool {
	if len(word) > 4 || !all(word, isASCIILower) || isPlainSyllable(word) {
		return false
	}
	if n := lettersBefore(word); n > 0 {
		return len(word)-n <= 2
	}
	_, canBeSaid := pronounce.Guess(word)
	return !canBeSaid
}

// cutBrand cuts a word before one of brandEndings: "kubet".
func cutBrand(word string) (start, ending string, ok bool) {
	for _, ending := range brandEndings {
		start, found := strings.CutSuffix(word, ending)
		switch {
		case !found, start == "":
		case ending == "city" && strings.HasSuffix(start, "i"): // "causticity"
		case isVowelLetter(ending[0]) && len(start) < 3: // "grapp"
		default:
			return start, ending, true
		}
	}
	return "", "", false
}

// readFullName reads a first name with the family name right after it: "jackiechan".
func (d *Dict) readFullName(word string) (phonemes string, ok bool) {
	for n := 4; n <= len(word)-2; n++ {
		if first, last := word[:n], word[n:]; firstNames.has(first) {
			if familyNames.has(last) {
				return d.readPart(first) + " " + d.readParts([]string{last}, vietnamese), true
			}
			if len(last) > 3 && d.canRead(last) {
				return d.readPart(first) + " " + d.readPart(last), true
			}
		}
	}
	return "", false
}

// readAfterApostrophe reads a word whose second letter is an apostrophe: "h'mong",
// "l'adroit".
func (d *Dict) readAfterApostrophe(word string) (phonemes string, ok bool) {
	if len(word) < 4 || word[1] != '\'' || isVowelLetter(word[0]) {
		return "", false
	}
	first, rest := word[:1], word[2:]
	if isVowelLetter(rest[0]) {
		return d.readPart(first + rest), true
	}
	switch first { // the letters for these sounds in Vietnamese
	case "k":
		first = "c"
	case "d":
		first = "đ"
	}
	before := d.spell(first, english)
	if d.hasVietnamese(first + "ờ") {
		before = d.readParts([]string{first + "ờ"}, vietnamese)
	}
	if isPlainSyllable(rest) {
		return before + " " + d.readParts([]string{rest}, vietnamese), true
	}
	return before + " " + d.readPart(rest), true
}

// readAroundApostrophe reads "kog'maw", the name of a figure in a game.
func (d *Dict) readAroundApostrophe(word string) (phonemes string, ok bool) {
	start, end, _ := strings.Cut(word, "'")
	if len(start) < 3 || len(end) < 3 || strings.Contains(end, "'") {
		return "", false
	}
	var parts []string
	for _, part := range []string{start, end} {
		if isPlainSyllable(part) && !englishWords().has(part) {
			parts = append(parts, d.readParts([]string{part}, vietnamese))
		} else {
			parts = append(parts, d.readPart(part))
		}
	}
	return strings.Join(parts, " "), true
}

// hasRoomForApostrophe reports whether word has an apostrophe only where one belongs, if
// at all: "k'ho", "obama's".
func hasRoomForApostrophe(word string) bool {
	if len(word) > 2 && word[1] == '\'' {
		word = word[2:]
	}
	word, ending, _ := strings.Cut(word, "'")
	return word != "" && strings.Contains(" s t d m ll re ve  ", " "+ending+" ") && !strings.Contains(ending, "'")
}

const vowelLetters = "aeiouy"

func isVowelLetter(c byte) bool { return strings.IndexByte(vowelLetters, c) >= 0 }

// lettersBefore returns how many letters at the start of a word are to be spelled, as
// nobody can say them: "vsmart", "nlplab".
func lettersBefore(word string) int {
	starts := func(n int) bool {
		if strings.HasPrefix(word[n:], "mc") {
			return true
		}
		for start := n; n < len(word)-1 && !isVowelLetter(word[n]); n++ {
			if !isVowelLetter(word[n+1]) && !wordStarts.has(word[n:n+2]) && (n == start || word[n] != 'h') {
				return false
			}
		}
		return true
	}
	if starts(0) {
		return 0
	}
	best := 0
	for n := 1; n < len(word)-1 && !isVowelLetter(word[n]); n++ {
		if len(word)-n > 2 && englishWords().has(word[n:]) {
			return n
		}
		if best == 0 && starts(n) {
			best = n
		}
	}
	return best
}

// readPart reads one of the two parts that a word was cut into, which may be no word
// itself: "ku" and "bet", "v" and "smart".
func (d *Dict) readPart(word string) string {
	if noParts.has(word) {
		if phonemes, ok := pronounce.Guess(word); ok {
			return phonemes
		}
	} else if phonemes, ok := d.lookup(word, english); ok {
		return phonemes
	}
	if phonemes, ok := d.readName(word); ok {
		return phonemes
	}
	if strings.ContainsAny(word, vowelLetters) {
		return d.cutWord(word, english)
	}
	return d.spell(word, english)
}

func (d *Dict) readParts(parts []string, lang language) string {
	var out []string
	for _, part := range parts {
		phonemes, ok := d.lookup(part, lang)
		if lang == english && englishWords().has(part) && !d.hasEnglish(part) && part != "viet" {
			phonemes, ok = pronounce.Lookup(part) // the dictionary has "run" in Vietnamese only
		}
		switch {
		case ok:
		case lang == english:
			phonemes = d.readPart(part)
		default:
			phonemes = d.cutWord(part, lang)
		}
		out = append(out, phonemes)
	}
	return strings.Join(out, " ")
}

var (
	// Short words that are parts of names in some places only.
	firstParts  = setOf(`my go is tv vn`)
	middleParts = setOf(`of in on to`)
	lastParts   = setOf(`go in up tv vn`)
	// Common words that are more often the end of a name or of a Latin word: "filmore".
	noLastParts = setOf(`ton son man men ham ring ling aria era ore ode odes ant den ker ares modes hire dens sky chi and
		own ago ash strum crates irate heron erodes`)

	// What only stands for something if it is alone: "ap" is no A P in "aptech".
	noParts = setOf(`ac ap av dr ea eu id mr st vs`)

	brandEndings = strings.Fields(`bet vip win club bank land homes home phone smart mart tech game shop show toy viet sub code tour
		soft link food house plus live life city pay car net web key bar box pro max care media
		school pearl sun post host hosting blog store travel film music sport sports news group hotel resort studio
		center market coffee fashion digital design academy beauty vn tv hd qr vina stein fly taxi
		online app office express academy play talk page coin com biz move bike star starter`)
	brandStarts = []string{"vina", "viet", "phim", "shop", "web"}

	// How English words start with two consonants, or names that are written in letters.
	wordStarts = setOf(`bh bl br ch chr cl cr cy cz dh dj dr dw dz fj fl fr gh gl gn gr gw gy hj kh kj kl kn kr kw ky lh ll lj ly
		mc my ng nh ny ph pf pl pn pr ps pt rh sc sh sj sk sl sm sn sp sq sr st sv sw sz th tj tr ts tw tz vl vr wh wr xh zh zl zw`)
)

// First names, as in the names of users and stars that are written without spaces.
var firstNames = setOf(`adam alan albert alex alexander alice amanda amber amelia andrea andrew andy angela angelina anna anne annie
	anthony antonio april aria ariana arthur ashley austin barbara becky benjamin bella betty billy bobby brad brandon brian britney
	bruce bruno bryan calvin camila carlos carol caroline cathy charles charlie charlotte chloe chris christian christina christine
	christopher cindy claire claudia clara connor cristiano cynthia daisy daniel danny david dean debbie dennis derek diana diego
	donald donna doris dorothy dylan eddie edward eddy elena elizabeth ella ellen elon emily emma emmanuel eric erica ethan evelyn
	fiona frank freddie gabriel gareth gary george gloria grace harry hannah harvey heather hector helen henry howard irene isabella
	jack jackie jackson jacob jake james jamie jane janet jasmine jason jeff jeffrey jennie jennifer jenny jeremy jerry jesse jessica
	jessie jimmy joan joanna john johnny jonathan jordan jose joseph joshua juan judy julia julian julie justin karen kate katherine
	katie katy keanu kelly kelvin kenny kenneth kevin kylian larry laura lauren leonardo leon leonard linda lionel lisa logan louis
	lucas lucy luis luke marco marcus margaret maria mark martin mary matt matthew megan michael michelle mike miley monica morgan
	nancy naomi natalie nathan neymar nicholas nick nicky nicole nicolas oliver olivia oscar pablo patricia patrick paul paula pedro
	peter philip phoebe rachel raymond rebecca richard ricky robert roger rosie roberto ronald ronaldo rose ruby russell ryan
	samantha sandra sara sarah scarlett scott sean selena sergio shawn simon sofia sophia sophie stacy stella stephanie stephen steve
	steven stewart summer susan suzy taylor teresa terry theresa thomas tiffany tommy tony tracy travis tyler vanessa victor victoria
	vincent vivian walter warren wendy whitney william willy zoey`)

// The names of most families in Vietnam.
var familyNames = setOf(`nguyen tran le pham hoang huynh phan vu vo dang bui do ho ngo duong ly truong dinh doan luong mai trinh cao lam`)

// longPart is how long a word must be that is a part of a name without being common.
const longPart = 6

// An englishWay is how to cut the first letters of a word into English words.
type englishWay struct {
	from     int  // where the last part starts
	parts    int  // how many there are, without those in the middle
	rare     int  // how many of them are not common
	letters  int  // in those parts
	shortest int  // of those parts
	isPhrase bool // whether it is like "cultofmac" or "wintowin"
	isBrand  bool // whether the last part is one of brandEndings
}

// isBetter reports whether to prefer a to b, which was found before and so has a longer
// last part: "top shell", not "tops hell".
func (a *englishWay) isBetter(b *englishWay) bool {
	if c := cmp.Compare(a.parts+a.rare, b.parts+b.rare); b.parts == 0 || c != 0 {
		return b.parts == 0 || c < 0
	}
	return a.isBrand && !b.isBrand // "sports link", not "sport slink"
}

// englishParts cuts a word into common English words, if they are long enough not to be
// there by chance: "gameshow", "cultofmac", but not "perrotta".
func (d *Dict) englishParts(word string) []string {
	canJoin := canJoin(word)
	best := make([]englishWay, len(word)+1)
	for i := range best {
		if i > 0 && best[i].parts == 0 {
			continue
		}
		for j := i + 2; j <= min(len(word), i+longestEnglish()); j++ {
			part := word[i:j]
			isRare := false
			if !isCommonPart(word, i, j) {
				if isRare = len(part) < len(word) && isRarePart(word, i, j, canJoin) && (d.hasEnglish(part) || isPlace(part)); !isRare {
					continue
				}
			}
			next := best[i]
			next.from = i
			if len(part) > 2 || i == 0 || j == len(word) {
				next.parts++
				next.letters += len(part)
				if next.shortest == 0 || len(part) < next.shortest {
					next.shortest = len(part)
				}
			}
			if isRare {
				next.rare++
			}
			next.isPhrase = next.isPhrase || part == "of" || part == "to" && word[:i] == word[j:]
			next.isBrand = j == len(word) && slices.Contains(brandEndings, part)
			if next.isBetter(&best[j]) {
				best[j] = next
			}
		}
	}
	switch all := best[len(word)]; {
	case all.parts < 2,
		all.rare > 0 && all.shortest < 4 && !strings.HasPrefix(word, "the"),
		all.parts == 2 && all.letters < 7 && !all.isPhrase,
		all.parts > 2 && all.letters < 4*all.parts:
		return nil
	}
	var parts []string
	for j := len(word); j > 0; j = best[j].from {
		parts = append(parts, word[best[j].from:j])
	}
	slices.Reverse(parts)
	return parts
}

// isCommonPart reports whether word[i:j] is a common word that may be a part of word.
func isCommonPart(word string, i, j int) bool {
	before, part, after := word[:i], word[i:j], word[j:]
	switch part {
	case "city":
		if strings.HasSuffix(before, "i") { // "causticity"
			return false
		}
	case "us":
		return after == "" && (strings.HasSuffix(before, "about") || strings.HasSuffix(before, "contact"))
	}
	if len(part) >= 3 && englishWords().has(part) && (after != "" || !noLastParts.has(part)) {
		return true
	}
	return before == "" && firstParts.has(part) || before != "" && after != "" && middleParts.has(part) ||
		before != "" && after == "" && lastParts.has(part)
}

// isRarePart reports whether word[i:j] is long enough to be a part of word without being
// common: "kubernetescluster". Where the parts are joined as in words of science, a
// shorter one is enough, too.
func isRarePart(word string, i, j int, canJoin bool) bool {
	n := j - i
	return n >= longPart || canJoin && (n == longPart-1 || n == longPart-2 && i == 0 && len(word) >= 10) && isJoint(word, i) && isJoint(word, j)
}

// isPlace reports whether word is a Vietnamese name without spaces: "hanoi", "saigon".
func isPlace(word string) bool {
	own, ok := ownWords()[word]
	return ok && own.lang == vietnamese && strings.Contains(own.reading, " ")
}

// isJoint reports whether word may be joined of two parts at i, or starts or ends there:
// "cyclo|phora", "flavi|frons".
func isJoint(word string, i int) bool {
	return i == 0 || i == len(word) || (word[i-1] == 'o' || word[i-1] == 'i') && word[i:] != "ensis"
}

// canJoin reports whether a word may be one of science, as it neither ends in
// a common word elsewhere ("sam|mobile") nor is a name from China.
func canJoin(word string) bool {
	for n := 1; n <= len(word)-5; n++ {
		if !isJoint(word, n) && englishWords().has(word[n:]) {
			return false
		}
	}
	_, isPinyin := pronounce.ReadPinyin(word)
	return !isPinyin
}

// canRead reports whether an English word is in one of the dictionaries.
func (d *Dict) canRead(word string) bool {
	_, ok := pronounce.Lookup(word)
	return ok || d.hasEnglish(word)
}

// vietnameseParts cuts a word into Vietnamese syllables that often follow each other:
// "nhaccuatui".
func (d *Dict) vietnameseParts(word string) []string {
	var parts []string
	pairs := 0
	isOpen := true          // "ma ri na" can be from anywhere
	typical, likely := 0, 0 // the sum of looksVietnamese, and for how many it is not 0
	for i, p := range d.splitSyllables(word) {
		if !p.isSyllable || !canBePart(p.text) {
			return nil
		}
		isOpen = isOpen && len(p.text) < 4 && !isVowelLetter(p.text[0]) && isVowelLetter(p.text[len(p.text)-1]) && !isVowelLetter(p.text[len(p.text)-2])
		if score := looksVietnamese(p.text); score > 0 {
			typical += score
			likely++
		}
		if i > 0 && strings.Contains(syllablePairs()[parts[i-1]], " "+p.text+" ") {
			pairs++
		}
		parts = append(parts, p.text)
	}
	if word[0] == 'x' {
		pairs++ // "xayda": few words of other languages start with an x
	}
	isLong := len(word) >= 3*len(parts) && (likely >= 2 || likely == 1 && len(parts) > 2) ||
		len(word) >= 12 && 2*len(word) >= 5*len(parts) && typical >= 3 // "quanaotreem"
	if len(parts) < 2 || isOpen && !isLong && len(parts) > 2 || !isLong && pairs < len(parts)-1-len(parts)/4 {
		return nil
	}
	return parts
}

// readMixed reads a word of Vietnamese syllables and common English words:
// "xemphimonline".
func (d *Dict) readMixed(word string) (phonemes string, ok bool) {
	parts := d.splitSyllables(word)
	typical := word[0] == 'x'
	for _, p := range parts {
		lang := vietnamese
		if p.isSyllable {
			typical = typical || looksVietnamese(p.text) == 2
		} else {
			lang = english
		}
		if p.isSyllable && !canBePart(p.text) || !p.isSyllable && (len(p.text) < 4 || !englishWords().has(p.text)) {
			return "", false
		}
		if phonemes != "" {
			phonemes += " "
		}
		phonemes += d.readParts([]string{p.text}, lang)
	}
	return phonemes, typical && len(parts) > 1 && len(word) >= 3*len(parts)
}

// canBePart is for the syllables that may be next to others in a word. The normalizer
// takes some more for syllables, such as "ce" and "pay".
func canBePart(syllable string) bool {
	switch {
	case len(syllable) < 2:
		return false
	case syllable[0] == 'c':
		return strings.IndexByte("eiy", syllable[1]) < 0
	}
	return syllable[0] != 'p' || syllable[1] == 'h'
}

// looksVietnamese returns 2 for a syllable that is hardly in any other language, and 1
// for one that is in few.
func looksVietnamese(syllable string) int {
	starts := func(s ...string) bool {
		return slices.ContainsFunc(s, func(s string) bool { return strings.HasPrefix(syllable, s) })
	}
	ends := func(s ...string) bool {
		return slices.ContainsFunc(s, func(s string) bool { return strings.HasSuffix(syllable, s) })
	}
	switch {
	case syllable == "phim", starts("ng", "nh", "kh"), ends("ng", "nh", "uu", "yeu", "oai", "uan", "uat", "uyen", "uyet", "iem", "ien", "iet", "iep", "iec", "ieu", "uoc", "uon", "uot", "uoi", "uom", "oan", "oat", "oac"):
		return 2
	case starts("ph", "th", "tr", "x", "gi", "ch"), ends("ai", "ay", "oi", "au", "ao", "eo", "ui"):
		return 1
	}
	return 0
}

// asciiLetters takes the accents off the letters of other languages: "düss" becomes
// "duss". It returns "" if there is anything else than letters from a to z and "'".
func asciiLetters(word string) string {
	if all(word, func(r rune) bool { return isASCIILower(r) || r == '\'' }) {
		return word
	}
	var b strings.Builder
	for _, r := range word {
		for i, r := range decompose(nil, r) {
			if isASCIILower(r) || r == '\'' {
				b.WriteRune(r)
			} else if i == 0 {
				return ""
			}
		}
	}
	return b.String()
}
