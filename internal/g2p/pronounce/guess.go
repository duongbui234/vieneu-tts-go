package pronounce

import (
	_ "embed"
	"fmt"
	"math"
	"slices"
	"strings"
	"sync"
)

// A Model guesses how a word sounds from how it is spelled. It has learned from a
// dictionary which letters stand for which sounds, and how likely each such unit is after
// the up to four units before it. Where it has not seen those, it goes by the last three,
// and so on, at a price.
//
// The units are numbered in the order of their letters, so that those for the same
// letters are neighbors. The contexts are a tree: below the root are the units, below
// each the units that came right after it, and so on. The data has, one after the other:
//
//	how many units there are, and nodes on each of the five levels (uint32 each)
//	each unit: how many letters, the letters, how many sounds, the sounds (see Sounds)
//	for each level, by node: the unit (uint16), what the unit costs there, what it costs
//	to leave the context of the node (a byte each) and, but on the last level, where its
//	children start on the next one (uint32)
//
// Costs are negative logarithms of probabilities, in steps of 1/CostSteps. Unit 0 is the
// start and unit 1 the end of a word.
type Model struct {
	units  []unit
	levels [Orders]level
	// The numbers of the units for one and for two letters.
	byLetters map[string][2]uint16
}

// Orders is how many units in a row the model looks at.
const Orders = 5

const CostSteps = 16

type unit struct{ letters, sounds string }

type level struct {
	units, costs, leaving, children string
}

const (
	wordStart = 0
	wordEnd   = 1
)

//go:embed guess.bin
var guessData string

var theModel = sync.OnceValue(func() *Model {
	m, err := ParseModel(guessData)
	if err != nil {
		panic(err)
	}
	return m
})

// Guess returns how a word in lower-case letters may sound. Letters are a to z and "'".
// It gives up if nobody could say that, as with "xabcxyz".
func Guess(word string) (phonemes string, ok bool) {
	if len(word) > 2 && word[:2] == "ng" && strings.IndexByte("aeiou", word[2]) >= 0 {
		// No English word starts so, but many people can say it here.
		if phonemes, ok = Guess(word[:1] + word[2:]); ok {
			phonemes = "ŋ" + strings.TrimPrefix(phonemes, "n")
		}
		return phonemes, ok
	}
	sounds := theModel().sounds(word)
	if !canBeSaid(sounds) {
		return "", false
	}
	if len(word) > 1 && word[0] == 'c' && strings.IndexByte("eiy", word[1]) >= 0 && strings.HasPrefix(sounds, Encode("tʃ")) {
		// Such names in CMUdict are mostly from Italy. Elsewhere most such words are Latin
		// or of medicine: "cefuroxime".
		sounds = Encode("s") + sounds[1:]
	}
	var b strings.Builder
	write(&b, fixStress(sounds))
	return b.String(), true
}

var (
	// The consonants that words of CMUdict start and end with, if at least three do, and
	// "phth".
	onsets = setOfSounds(`st pɹ bɹ kɹ ɡɹ tɹ kl fɹ sp sk bl fl pl dɹ stɹ kw sl ɡl sw sn sm kj ʃɹ hj skɹ bj mj spɹ tw θɹ fj ʃw
		skw ʃl pj ɡw ʃm ʃn dw spl ɡj ts sv dj zw bw vl vɹ sf hw hɹ mɹ kn sɹ tj zl skj kv nj hl θw pw spj skl
		lj ml ʃt fw vj fθ`)
	codas = setOfSounds(`nz ts lz ks st nt nd ld dz nts mz ɹz sts ns ŋz ɹd ps kt ɹt zd ŋk ndz vz lt ɡz bz pt ft fs ɹn ɹk mp
		lts ɹts md kts ŋks ldz sk ɹdz ʃt lf dʒd vd ndʒ θs ɹks ɹf ntʃ ɹm ɹs tʃt lk nst ɹp fts kst ɹnz ɡd bd
		mps ɹmz ɹst lm ɹθ ɹɡ nθ ɹdʒ mpt ŋkt ɹmd ndʒd sks ɹb lp ntʃt pf lvz ɹps lmz pts lfs ɹʃ lks ltʃ ɹtʃ ŋd
		ɹl lb ɹkt ls nsk sp lv ʃk nʃ lvd ɹlz lθ ɹnd ðz ɹdʒd mpf mf ðd nθs ɹv skt lst ɹsk lʃ ɹbz ɹfs lps mpts
		ŋɡ ɹθs pst sps ɹtʃt ɹvz ldʒ lɡ ln
		ksts nzd spt lkt ʒd ɹvd θt lsk ŋst ŋkts lbz ɹɡz lft lmd tsk lθs ldʒd ltʃt nft lpt ɹbd nf sm ðm zm`)
)

func setOfSounds(list string) map[string]bool {
	set := map[string]bool{"": true}
	for _, s := range strings.Fields(list) {
		set[Encode(s)] = true
	}
	for i := range consonants {
		set[string([]byte{byte(i)})] = true
	}
	return set
}

// canBeSaid reports whether there is a vowel, and nowhere more consonants side by side
// than English words have.
func canBeSaid(sounds string) bool {
	syllabic := Encode("n̩")[0]
	before := -1 // the last vowel
	for i := 0; i <= len(sounds); i++ {
		if i < len(sounds) && !isVowel(sounds[i]) && sounds[i] != syllabic {
			continue
		}
		run := sounds[before+1 : i]
		fits := false
		for k := 0; k <= len(run) && !fits; k++ {
			// The first k end a syllable, and the others start one.
			fits = codas[run[:k]] && onsets[run[k:]] && (before >= 0 || k == 0) && (i < len(sounds) || k == len(run))
		}
		if !fits {
			return false
		}
		if i == len(sounds) {
			break
		}
		before = i
	}
	return before >= 0
}

// ParseModel reads the data of a model. It finds out if some is missing or too much, but
// takes the numbers in it to be right.
func ParseModel(data string) (*Model, error) {
	isShort := false
	cut := func(n int) string {
		if n > len(data) {
			isShort = true
			n = len(data)
		}
		part := data[:n]
		data = data[n:]
		return part
	}
	header := cut(4 * (1 + Orders))
	if isShort {
		return nil, fmt.Errorf("pronounce: the model has no header")
	}
	text := func() string {
		if n := cut(1); n != "" {
			return cut(int(n[0]))
		}
		return ""
	}
	m := &Model{byLetters: map[string][2]uint16{}}
	for i := range u32(header, 0) {
		letters := text()
		m.units = append(m.units, unit{letters, text()})
		if isShort {
			break
		}
		span, ok := m.byLetters[letters]
		if !ok {
			span[0] = uint16(i)
		}
		span[1] = uint16(i) + 1
		m.byLetters[letters] = span
	}
	for k := range m.levels {
		n := int(u32(header, 1+k))
		m.levels[k] = level{units: cut(2 * n), costs: cut(n)}
		if k < Orders-1 {
			m.levels[k].leaving, m.levels[k].children = cut(n), cut(4*(n+1))
		}
	}
	if isShort {
		return nil, fmt.Errorf("pronounce: the model ends early")
	}
	if data != "" {
		return nil, fmt.Errorf("pronounce: the model has %d bytes too many", len(data))
	}
	return m, nil
}

func u16(s string, i int) uint16 { return uint16(s[2*i]) | uint16(s[2*i+1])<<8 }

func u32(s string, i int) uint32 {
	s = s[4*i:][:4]
	return uint32(s[0]) | uint32(s[1])<<8 | uint32(s[2])<<16 | uint32(s[3])<<24
}

// A path is a way to read the start of a word.
type path struct {
	cost int32
	unit uint16
	back int32 // the path before the last unit, in the list of all paths, or -1
	// The last units, the newest in the lowest bits. Paths with the same ones go on alike.
	last uint64
	// The nodes of the last units, of as many as the index says plus one, or -1.
	nodes [Orders - 1]int32
}

// hopeless is how much more than the first one a path may cost. A path that is so much
// worse hardly ever comes out best in the end.
const hopeless = 6 * CostSteps

// beam is how many paths are followed from each letter.
const beam = 8

// Guess returns how a word may sound.
func (m *Model) Guess(word string) string {
	var b strings.Builder
	write(&b, fixStress(m.sounds(word)))
	return b.String()
}

// sounds returns what is most likely under the model.
func (m *Model) sounds(word string) string {
	all := []path{{unit: wordStart, back: -1, last: wordStart + 1, nodes: [Orders - 1]int32{wordStart, -1, -1, -1}}}
	type candidate struct {
		cost int32
		unit uint16
		from int32
	}
	// What can come next, by how many letters it is away.
	waiting := [3][]candidate{{}, {}, {}}
	starts := []int32{0} // the paths up to here
	costs := make([]int32, 0, 64)
	extend := func(from int32, letters string, next *[]candidate) {
		span, ok := m.byLetters[letters]
		if !ok {
			return
		}
		p := &all[from]
		costs = costs[:0]
		for range span[1] - span[0] {
			costs = append(costs, -1)
		}
		missing := len(costs)
		leave := p.cost
		// The longest context comes first.
		for k := Orders - 1; k >= 0 && missing > 0; k-- {
			lo, hi := 0, len(m.levels[0].units)/2
			if k > 0 {
				node := p.nodes[k-1]
				if node < 0 {
					continue
				}
				above := &m.levels[k-1]
				lo, hi = int(u32(above.children, int(node))), int(u32(above.children, int(node)+1))
			}
			at := &m.levels[k]
			for i := search(at.units, lo, hi, span[0]); i < hi; i++ {
				u := u16(at.units, i)
				if u >= span[1] {
					break
				}
				if c := &costs[u-span[0]]; *c < 0 {
					*c = leave + int32(at.costs[i])
					missing--
				}
			}
			if k > 0 {
				leave += int32(m.levels[k-1].leaving[p.nodes[k-1]])
			}
		}
		limit := int32(math.MaxInt32)
		if len(*next) > 0 {
			limit = (*next)[0].cost + hopeless
		}
		for i, c := range costs {
			if c >= 0 && c < limit {
				*next = append(*next, candidate{c, span[0] + uint16(i), from})
			}
		}
	}
	for i := 0; i < len(word); i++ {
		for _, from := range starts {
			extend(from, word[i:i+1], &waiting[1])
			if i+2 <= len(word) {
				extend(from, word[i:i+2], &waiting[2])
			}
		}
		waiting[0], waiting[1], waiting[2] = waiting[1], waiting[2], waiting[0][:0]
		if len(waiting[0])+len(waiting[1]) == 0 {
			continue // without the letter, as no unit has it
		}
		starts = starts[:0]
		for len(starts) < beam && len(waiting[0]) > 0 {
			at := 0
			for i, c := range waiting[0] {
				if best := waiting[0][at]; c.cost < best.cost || c.cost == best.cost && (c.unit < best.unit || c.unit == best.unit && c.from < best.from) {
					at = i
				}
			}
			c := waiting[0][at]
			rest := len(waiting[0]) - 1
			waiting[0][at] = waiting[0][rest]
			waiting[0] = waiting[0][:rest]
			before := &all[c.from]
			last := before.last<<16 | uint64(c.unit+1)
			if slices.ContainsFunc(starts, func(s int32) bool { return all[s].last == last }) {
				continue
			}
			p := path{cost: c.cost, unit: c.unit, back: c.from, last: last}
			for k := range p.nodes {
				p.nodes[k] = -1
				at := &m.levels[k]
				lo, hi := 0, len(at.units)/2
				if k > 0 {
					node := before.nodes[k-1]
					if node < 0 {
						continue
					}
					children := m.levels[k-1].children
					lo, hi = int(u32(children, int(node))), int(u32(children, int(node)+1))
				}
				if i := search(at.units, lo, hi, c.unit); i < hi && u16(at.units, i) == c.unit {
					p.nodes[k] = int32(i)
				}
			}
			all = append(all, p)
			starts = append(starts, int32(len(all)-1))
		}
	}
	waiting[0] = waiting[0][:0]
	for _, from := range starts {
		extend(from, "", &waiting[0])
	}
	bestPath, bestCost := int32(-1), int32(math.MaxInt32)
	for _, c := range waiting[0] {
		if c.unit == wordEnd && c.cost < bestCost {
			bestPath, bestCost = c.from, c.cost
		}
	}
	var parts []string
	for p := bestPath; p >= 0; p = all[p].back {
		parts = append(parts, m.units[all[p].unit].sounds)
	}
	slices.Reverse(parts)
	return strings.Join(parts, "")
}

// search returns the first place from lo on whose unit is not below u, or hi.
func search(units string, lo, hi int, u uint16) int {
	for lo < hi {
		if mid := (lo + hi) / 2; u16(units, mid) < u {
			lo = mid + 1
		} else {
			hi = mid
		}
	}
	return lo
}

// fixStress sees to it that one syllable is the loudest, as in each word of a dictionary:
// if the model has none, one with a full vowel.
func fixStress(sounds string) string {
	s := []byte(sounds)
	loudest := -1
	for i, c := range s {
		if !isVowel(c) || stress(c) != 1 {
			continue
		}
		if loudest >= 0 {
			s[i] = withStress(c, 2)
		} else {
			loudest = i
		}
	}
	for _, fits := range []func(c byte) bool{
		func(c byte) bool { return stress(c) == 2 },
		func(c byte) bool { return fullVowels[c] == 0 },
		func(byte) bool { return true },
	} {
		for i, c := range s {
			if loudest < 0 && isVowel(c) && fits(c) {
				loudest = i
				if full, ok := fullVowels[c]; ok {
					c = full
				}
				s[i] = withStress(c, 1)
			}
		}
	}
	return string(s)
}
