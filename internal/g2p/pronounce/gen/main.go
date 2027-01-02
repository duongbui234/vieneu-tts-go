// Writes ../dict.bin and ../guess.bin:
//
//	go run ./internal/g2p/pronounce/gen CMUDICT
//
// CMUDICT is the directory of https://github.com/cmusphinx/cmudict at commit 7479086.
package main

import (
	"bufio"
	_ "embed"
	"flag"
	"fmt"
	"log"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
)

// An entry is a word of CMUdict.
type entry struct {
	word     string
	phones   []string   // the reading to take
	readings [][]string // all of them
}

var reWord = regexp.MustCompile(`^[a-z][a-z']*$`)

func readCMU(dir string) ([]entry, error) {
	f, err := os.Open(filepath.Join(dir, "cmudict.dict"))
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var entries []entry
	at := map[string]int{}
	s := bufio.NewScanner(f)
	for s.Scan() {
		line, _, _ := strings.Cut(s.Text(), "#")
		fields := strings.Fields(line)
		if len(fields) < 2 {
			return nil, fmt.Errorf("odd line %q", s.Text())
		}
		word, _, _ := strings.Cut(fields[0], "(") // the second reading of "read" is "read(2)"
		if !reWord.MatchString(word) {
			continue
		}
		i, ok := at[word]
		if !ok {
			i = len(entries)
			at[word] = i
			entries = append(entries, entry{word: word})
		}
		entries[i].readings = append(entries[i].readings, fields[1:])
	}
	if err := s.Err(); err != nil {
		return nil, err
	}
	for i := range entries {
		entries[i].choose()
	}
	// "shh" has no vowel.
	entries = slices.DeleteFunc(entries, func(e entry) bool { return !hasStress(e.phones, "012") })
	slices.SortFunc(entries, func(a, b entry) int { return strings.Compare(a.word, b.word) })
	return entries, nil
}

// others has the words of which the first reading in CMUdict is not the one to take, such
// as "without" with the sound of "thin". It was found by listing those that sea-g2p does not
// read like the first reading but like another, and leaving out those where it is wrong. The
// second one is meant, or that after the colon.
//
//go:embed second.txt
var others string

var chosen = func() map[string]int {
	n := map[string]int{}
	for _, word := range strings.Fields(others) {
		word, number, found := strings.Cut(word, ":")
		n[word] = 2
		if found {
			n[word], _ = strconv.Atoi(number)
		}
	}
	return n
}()

// choose takes the first reading, if it has a loudest syllable. If not, it is either one
// of a word without any, or a shorter one, such as "gam" for "gmbh".
func (e *entry) choose() {
	if n := chosen[e.word]; n > 0 && n <= len(e.readings) {
		e.phones = e.readings[n-1]
		return
	}
	e.phones = e.readings[0]
	for _, phones := range e.readings {
		if !isWeak(e.word) && hasStress(phones, "1") {
			e.phones = phones
			return
		}
	}
}

func hasStress(phones []string, digits string) bool {
	return slices.ContainsFunc(phones, func(p string) bool { return strings.ContainsAny(p, digits) })
}

// A piece is one or two letters with the none to two phones that they stand for.
type piece struct{ letters, phones string }

// align finds which letters stand for which phones, by the most likely way under the
// counts of the round before, if any.
func align(e *entry, cost map[piece]float64) []piece {
	type step struct {
		cost       float64
		from, back int
		ok         bool
	}
	n, m := len(e.word), len(e.phones)
	table := make([]step, (n+1)*(m+1))
	table[0].ok = true
	for i := 0; i <= n; i++ {
		for j := 0; j <= m; j++ {
			base := table[i*(m+1)+j]
			if !base.ok {
				continue
			}
			for letters := 1; letters <= 2 && i+letters <= n; letters++ {
				for phones := 0; phones <= 2 && j+phones <= m; phones++ {
					if letters == 2 && phones == 2 {
						continue
					}
					c := 2*float64(letters-1) + 1.5*math.Abs(float64(phones-1))
					if cost != nil {
						var seen bool
						if c, seen = cost[piece{e.word[i : i+letters], strings.Join(e.phones[j:j+phones], " ")}]; !seen {
							c = 14
						}
					}
					to := &table[(i+letters)*(m+1)+j+phones]
					if c += base.cost; !to.ok || c < to.cost {
						*to = step{c, letters, phones, true}
					}
				}
			}
		}
	}
	if !table[len(table)-1].ok {
		return nil
	}
	var pieces []piece
	for i, j := n, m; i > 0; {
		s := table[i*(m+1)+j]
		pieces = append(pieces, piece{e.word[i-s.from : i], strings.Join(e.phones[j-s.back:j], " ")})
		i, j = i-s.from, j-s.back
	}
	slices.Reverse(pieces)
	return pieces
}

const rounds = 5

// lastCost is what the pieces cost after the last round.
var lastCost map[piece]float64

func alignAll(entries []entry) [][]piece {
	var cost map[piece]float64
	aligned := make([][]piece, len(entries))
	for range rounds {
		var wg sync.WaitGroup
		for part := range 8 {
			wg.Go(func() {
				for i := part; i < len(entries); i += 8 {
					aligned[i] = align(&entries[i], cost)
				}
			})
		}
		wg.Wait()
		counts, total := map[piece]int{}, 0
		for _, pieces := range aligned {
			for _, p := range pieces {
				counts[p]++
				total++
			}
		}
		cost = make(map[piece]float64, len(counts))
		for p, n := range counts {
			cost[p] = -math.Log(float64(n) / float64(total))
		}
		lastCost = cost
	}
	return aligned
}

var compare = flag.String("compare", "", "say how far the sounds are from those of this sea_g2p.bin")
var top = flag.Int("top", 50, "how many changes of sounds to show for -compare")

func main() {
	log.SetFlags(0)
	flag.Parse()
	entries, err := readCMU(flag.Arg(0))
	if err != nil {
		log.Fatal(err)
	}
	aligned := alignAll(entries)
	if *compare != "" {
		compareWith(*compare, entries, aligned)
		checkGuess(*compare, entries, aligned)
		return
	}
	var words [][2]string
	var toLearn [][]unit
	for i, e := range entries {
		if aligned[i] == nil {
			continue // "aaa" is read "triple a"
		}
		us, sounds := units(e.word, aligned[i]), ""
		for _, u := range us {
			sounds += u.sounds
		}
		words = append(words, [2]string{e.word, sounds})
		if len(e.word) > 1 {
			toLearn = append(toLearn, us)
		}
	}
	for name, data := range map[string][]byte{"dict.bin": pack(words), "guess.bin": learn(toLearn)} {
		if err := os.WriteFile(filepath.Join("internal/g2p/pronounce", name), data, 0o644); err != nil {
			log.Fatal(err)
		}
		fmt.Println(name, len(data), "bytes")
	}
	fmt.Println(len(words), "words")
}
