package vieneu

import (
	"cmp"
	"context"
	"math"
	"regexp"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/duongbui234/vieneu-tts-go/internal/g2p"
)

// This file follows vieneu_utils/phonemize_text.py and core_utils.py of VieNeu-TTS
// 3.9.2 (https://github.com/pnnbao97/VieNeu-TTS, Apache-2.0): how a text is cut into
// chunks that the model reads in one go, and what is between them. Lengths are in
// characters, and those of a chunk are of the normalized text.

const (
	maxChunk = 256
	// A rest of up to tailSlack characters stays with the chunk before, although that
	// gets too long.
	tailSlack = 15
	// A chunk with fewer characters is put together with a neighbour: the model tends to
	// make up words after one or two words alone.
	minChunk = 20
	// A longer sentence is cut before it is normalized. That bounds how long the
	// normalizer works on one, and so the time until a cancelled call ends.
	maxSentence = 2000
)

// gap is the kind of border between two chunks. A larger one is a longer pause.
type gap int

const (
	insideSentence gap = iota
	betweenSentences
	betweenParagraphs
	atPauseMark // paragraphs with a line between them that has nothing to say, such as "***"
)

// textChunk is normalized text for one pass of the model.
type textChunk struct {
	text   string
	before gap // what separates it from the chunk before
	spoken int // characters without cues
}

func newTextChunk(text string, before gap) textChunk {
	spoken := strings.TrimFunc(reCue.ReplaceAllString(text, ""), isSpace)
	return textChunk{text, before, utf8.RuneCountInString(spoken)}
}

// reCue matches a cue, such as laughing, in a normalized text.
var reCue = regexp.MustCompile(`<\|emotion_\d+\|>`)

// splitText cuts a text into chunks. It cuts the raw text into sentences first, as
// normalizing removes the quotes and brackets that show where one ends.
func splitText(ctx context.Context, text string, normalize func(string) string) ([]textChunk, error) {
	var chunks []textChunk
	before := betweenParagraphs
	for line := range strings.FieldsFuncSeq(text, func(r rune) bool { return r == '\r' || r == '\n' }) {
		if strings.TrimFunc(line, isSpace) == "" {
			continue
		}
		sentences, err := normalizeLine(ctx, line, normalize)
		if err != nil {
			return nil, err
		}
		if sentences == nil {
			before = atPauseMark
			continue
		}
		for _, packed := range pack(sentences) {
			c := newTextChunk(g2p.PuncNorm(packed), before)
			chunks = append(chunks, c)
			before = gapAfter(c.text)
		}
		before = betweenParagraphs
	}
	return mergeShort(chunks), nil
}

// gapAfter returns the kind of border that the end of a chunk makes.
func gapAfter(text string) gap {
	if strings.HasSuffix(text, ".") || strings.HasSuffix(text, "!") || strings.HasSuffix(text, "?") {
		return betweenSentences
	}
	return insideSentence
}

// normalizeLine returns the normalized sentences of a line, or nil if there is nothing
// to say in it. Lines such as "=====" count as that too, although the normalizer has
// words for some signs.
func normalizeLine(ctx context.Context, line string, normalize func(string) string) ([]string, error) {
	if !speakable(line) {
		return nil, nil
	}
	var sentences []string
	any := false
	for _, whole := range splitSentences(line) {
		for _, s := range cutSentence(whole) {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			s = normalize(s)
			sentences = append(sentences, s)
			any = any || speakable(s)
		}
	}
	if !any {
		return nil, nil
	}
	return sentences, nil
}

// speakable reports whether there is more than marks in a text. It works for raw and
// normalized text and for phonemes, where the name of a cue has letters too.
func speakable(s string) bool {
	return strings.ContainsFunc(s, func(r rune) bool { return unicode.IsLetter(r) || unicode.IsNumber(r) })
}

// isSpace is Python's str.isspace, which also takes four control characters.
func isSpace(r rune) bool { return unicode.IsSpace(r) || 0x1c <= r && r <= 0x1f }

const (
	sentenceEnds = ".!?…"
	openers      = "([{“‘«‹「『"
	closers      = ")]}”’»›」』"
)

// splitSentences cuts a line after the marks that end a sentence, if they are not in
// quotes or brackets: «"Anh đi đâu? Bao giờ về?", cô hỏi.» is one sentence.
func splitSentences(line string) []string {
	text := []rune(line)
	sentences, balanced := scanSentences(text, true)
	if !balanced {
		// One quote too many must not make a single sentence of all the rest.
		sentences, _ = scanSentences(text, false)
	}
	return sentences
}

// scanSentences also reports whether all quotes and brackets are closed.
func scanSentences(text []rune, quotes bool) (sentences []string, balanced bool) {
	add := func(part []rune) {
		if s := strings.TrimFunc(string(part), isSpace); s != "" {
			sentences = append(sentences, s)
		}
	}
	start, depth, inQuote := 0, 0, false
	for i := 0; i < len(text); {
		switch r := text[i]; {
		case quotes && r == '"':
			inQuote = !inQuote
		case quotes && strings.ContainsRune(openers, r):
			depth++
		case quotes && strings.ContainsRune(closers, r):
			depth = max(0, depth-1)
		case strings.ContainsRune(sentenceEnds, r) && depth == 0 && !inQuote:
			end := i + 1
			for end < len(text) && strings.ContainsRune(sentenceEnds, text[end]) {
				end++
			}
			for end < len(text) && strings.ContainsRune(closers+`"'`, text[end]) {
				end++
			}
			// Without a space after it, it is the dot of "3.5" or "8.30".
			if end == len(text) || isSpace(text[end]) {
				add(text[start:end])
				start = end
			}
			i = end
			continue
		}
		i++
	}
	add(text[start:])
	return sentences, depth == 0 && !inQuote
}

// cutSentence cuts a sentence into parts of at most maxSentence characters: after the
// end of a sentence, which can be there in a quotation, or else at a space, or else
// anywhere. The official package does not do this.
func cutSentence(sentence string) []string {
	if len(sentence) <= maxSentence {
		return []string{sentence}
	}
	var parts []string
	text := []rune(sentence)
	for len(text) > maxSentence {
		last := func(ok func(i int) bool) int {
			for i := maxSentence; i > 0; i-- {
				if isSpace(text[i]) && ok(i) {
					return i
				}
			}
			return 0
		}
		cut := cmp.Or(
			last(func(i int) bool { return strings.ContainsRune(sentenceEnds, text[i-1]) }),
			last(func(int) bool { return true }),
			maxSentence)
		parts = append(parts, strings.TrimFunc(string(text[:cut]), isSpace))
		for text = text[cut:]; isSpace(text[0]); { // the last one is no space
			text = text[1:]
		}
	}
	return append(parts, string(text))
}

// pack joins normalized sentences into texts of about maxChunk characters. Only a
// longer sentence is cut: after a comma or the like, or else between words.
func pack(sentences []string) []string {
	var chunks []string
	open, length := "", 0 // the last chunk, which may still grow
	flush := func() {
		if open != "" {
			chunks = append(chunks, open)
		}
		open, length = "", 0
	}
	add := func(s string) {
		n := utf8.RuneCountInString(s)
		if length > 0 && fits(length, n, maxChunk) {
			open, length = open+" "+s, length+1+n
			return
		}
		flush()
		if n > maxChunk {
			pieces := splitLong(s, maxChunk)
			last := len(pieces) - 1
			chunks = append(chunks, pieces[:last]...)
			s, n = pieces[last], utf8.RuneCountInString(pieces[last])
		}
		open, length = s, n
	}
	for _, s := range sentences {
		s = strings.TrimFunc(s, isSpace)
		switch {
		case s == "":
		case utf8.RuneCountInString(s) <= maxChunk:
			add(s)
		default:
			flush()
			for _, part := range splitAfterCommas(s) {
				add(part)
			}
		}
	}
	flush()
	return chunks
}

// fits reports whether n more characters may follow a space after length others.
func fits(length, n, limit int) bool {
	total, slack := length+1+n, min(tailSlack, limit/8)
	return total <= limit || n <= slack && total <= limit+slack
}

// splitAfterCommas cuts a text at the spaces after the marks that are inside of a
// sentence.
func splitAfterCommas(s string) []string {
	var parts []string
	start, space, previous := 0, false, rune(0) // space: in the spaces after a mark
	for i, r := range s {
		switch {
		case space && !isSpace(r):
			start, space = i, false
		case !space && isSpace(r) && strings.ContainsRune(",;:-–—", previous):
			parts = append(parts, s[start:i])
			space = true
		}
		previous = r
	}
	return append(parts, s[start:])
}

var (
	// Words before which a clause begins, alone or with the next word. A cut there
	// sounds natural.
	connectives = setOf("và nhưng hoặc song rồi nên vì nếu khi để do bởi")
	// Two words that belong together, so that there is no cut between them.
	connectivePairs = map[[2]string]bool{
		{"sau", "khi"}: true, {"trước", "khi"}: true, {"trong", "khi"}: true, {"mỗi", "khi"}: true,
		{"đến", "khi"}: true, {"tới", "khi"}: true, {"cho", "nên"}: true, {"cho", "đến"}: true,
		{"bởi", "vì"}: true, {"nếu", "như"}: true, {"tuy", "nhiên"}: true, {"thế", "nhưng"}: true,
		{"vì", "vậy"}: true, {"vì", "thế"}: true, {"do", "đó"}: true, {"sau", "đó"}: true,
	}
	// Words of numbers. Some are other words too, which does no harm.
	numberWords = setOf("không một mốt hai ba bốn tư năm lăm sáu bảy tám chín mười mươi trăm nghìn ngàn " +
		"triệu tỷ tỉ linh lẻ phẩy chấm")
)

func setOf(words string) map[string]bool {
	set := map[string]bool{}
	for _, w := range strings.Fields(words) {
		set[w] = true
	}
	return set
}

// plainWord returns a word without quotes and brackets, in lower case.
func plainWord(word string) string {
	return strings.ToLower(strings.Trim(word, "\"'“”‘’()[]«»…"))
}

func isNumberWord(word string) bool {
	return numberWords[word] || word != "" && strings.TrimFunc(word, unicode.IsDigit) == ""
}

// reEnglish matches an English part at the start of a normalized text.
var reEnglish = regexp.MustCompile(`(?is)^<en>.*?</en>`)

// words cuts a text at spaces, but not inside of English parts.
func words(s string) []string {
	var out []string
	for {
		if s = strings.TrimLeftFunc(s, isSpace); s == "" {
			return out
		}
		end := len(reEnglish.FindString(s))
		if end == 0 {
			if end = strings.IndexFunc(s, isSpace); end < 0 {
				end = len(s)
			}
		}
		out, s = append(out, s[:end]), s[end:]
	}
}

// splitLong cuts a text without commas into parts of about the same length, which is
// at most limit unless a single word is longer.
func splitLong(part string, limit int) []string {
	words := words(part)
	// ends[i] is the length of the first i words, each with a space after it.
	ends := make([]int, len(words)+1)
	for i, w := range words {
		ends[i+1] = ends[i] + utf8.RuneCountInString(w) + 1
	}
	span := func(from, to int) int { return max(0, ends[to]-ends[from]-1) }

	var pieces []string
	for start := 0; start < len(words); {
		rest := span(start, len(words))
		end := len(words)
		if rest > limit {
			full := start + 1
			for full < len(words) && span(start, full+1) <= limit {
				full++
			}
			if !fits(span(start, full), span(full, len(words)), limit) {
				parts := (rest + limit - 1) / limit
				end = balancedCut(words, span, start, float64(rest)/float64(parts), limit)
			}
		}
		pieces = append(pieces, strings.Join(words[start:end], " "))
		start = end
	}
	return pieces
}

// balancedCut returns where to end a piece of words that begins at start, so that its
// length is at most limit and close to target: before a connective if the piece has a
// third of the limit then, or else between any two words that do not belong together.
func balancedCut(words []string, span func(from, to int) int, start int, target float64, limit int) int {
	word := func(i int) string {
		if i < len(words) {
			return plainWord(words[i])
		}
		return ""
	}
	type choice struct {
		end      int
		distance float64
	}
	natural, plain := choice{distance: math.Inf(1)}, choice{distance: math.Inf(1)}
	last := start + 1
	for end := start + 1; end < len(words); end++ {
		length := span(start, end)
		if length > limit {
			break
		}
		last = end
		previous, next := word(end-1), word(end)
		if connectivePairs[[2]string{previous, next}] {
			continue
		}
		c := choice{end, math.Abs(float64(length) - target)}
		starts := connectives[next] || connectivePairs[[2]string{next, word(end + 1)}]
		if starts && !connectives[previous] && length >= limit/3 && c.distance < natural.distance {
			natural = c
		}
		if !(isNumberWord(previous) && isNumberWord(next)) && c.distance < plain.distance {
			plain = c
		}
	}
	if end := cmp.Or(natural.end, plain.end); end > 0 {
		return end
	}
	for last > start+1 && connectivePairs[[2]string{word(last - 1), word(last)}] {
		last--
	}
	return last
}

// mergeShort puts chunks of less than minChunk characters together with a neighbour,
// the shortest ones first. It prefers the side with the shorter pause, and then the
// shorter neighbour, and then the right one. The pause between the two gets lost.
func mergeShort(chunks []textChunk) []textChunk {
	join := func(left, right textChunk) textChunk {
		return newTextChunk(left.text+" "+right.text, left.before)
	}
	size := func(c textChunk) int { return utf8.RuneCountInString(c.text) }
	// Chunks only get longer, so that one pass for each length goes from the shortest to
	// the longest.
	for spoken := range minChunk {
		merged := chunks[:0]
		for rest := chunks; len(rest) > 0; {
			c := rest[0]
			rest = rest[1:]
			for c.spoken == spoken && size(c) <= maxChunk { // many cues can be too long already
				if len(rest) == 0 && len(merged) == 0 {
					break
				}
				left := len(rest) == 0
				if !left && len(merged) > 0 {
					l, r := merged[len(merged)-1], rest[0]
					toLeft, toRight := max(c.before, betweenSentences), max(r.before, betweenSentences)
					left = cmp.Or(cmp.Compare(toLeft, toRight), cmp.Compare(size(l), size(r))) < 0
				}
				if left {
					c = join(merged[len(merged)-1], c)
					merged = merged[:len(merged)-1]
					break
				}
				c = join(c, rest[0])
				rest = rest[1:]
			}
			merged = append(merged, c)
		}
		chunks = merged
	}
	return chunks
}

// cutChunk cuts a chunk that is too long for the model into parts, or returns nil if it
// is so short that this would not help. Each part has at most about three quarters of
// its characters, so that cutting them again comes to an end.
func cutChunk(c textChunk) []textChunk {
	size := utf8.RuneCountInString(c.text)
	half := (size + 1) / 2
	if half < minChunk {
		return nil
	}
	pieces := splitLong(c.text, half)
	// splitLong never cuts a word. At most one can be most of the text.
	if i := slices.IndexFunc(pieces, func(p string) bool { return utf8.RuneCountInString(p) > size*3/4 }); i >= 0 {
		left, right := halveWord(pieces[i])
		pieces = slices.Replace(pieces, i, i+1, left, right)
	}
	chunks := make([]textChunk, len(pieces))
	before := c.before
	for i, p := range pieces {
		chunks[i] = newTextChunk(g2p.PuncNorm(p), before)
		before = gapAfter(chunks[i].text)
	}
	return chunks
}

// halveWord cuts what words takes for one near its middle. An English part is cut at a
// space if there is one near, and becomes two English parts.
func halveWord(word string) (left, right string) {
	start, end := "", ""
	if reEnglish.FindString(word) == word {
		start, end = "<en>", "</en>"
		word = word[len(start) : len(word)-len(end)]
	}
	text := []rune(word)
	cut := len(text) / 2
	for d := range len(text) / 6 {
		if isSpace(text[cut-d]) {
			cut -= d
			break
		}
		if isSpace(text[cut+d]) {
			cut += d
			break
		}
	}
	return start + string(text[:cut]) + end, start + strings.TrimLeftFunc(string(text[cut:]), isSpace) + end
}
