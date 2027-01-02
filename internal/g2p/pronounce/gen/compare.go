package main

import (
	"fmt"
	"log"
	"math/rand/v2"
	"os"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/duongbui234/vieneu-tts-go/internal/g2p"
	"github.com/duongbui234/vieneu-tts-go/internal/g2p/pronounce"
)

var reSound = regexp.MustCompile(`[ˈˌ]?(?:tʃ|dʒ|aʊ|aɪ|eɪ|oʊ|ɔɪ|n̩|.ː|.)`)

func compareWith(path string, entries []entry, aligned [][]piece) {
	dict, err := g2p.OpenDict(path)
	if err != nil {
		log.Fatal(err)
	}
	list, err := os.ReadFile("internal/g2p/data/en_top_words.txt")
	if err != nil {
		log.Fatal(err)
	}
	common := map[string]bool{}
	for _, w := range strings.Fields(string(list)) {
		common[w] = true
	}
	r := rand.New(rand.NewPCG(1, 2))
	for _, only := range []bool{true, false} {
		words, right, wrong, total := 0, 0, 0, 0
		swaps, examples := map[[2]string]int{}, map[[2]string][]string{}
		for i, e := range entries {
			if only && !common[e.word] || len(e.word) < 3 || aligned[i] == nil {
				continue
			}
			want, ok := dict.LookupMerged(e.word)
			if _, en, shared := dict.LookupCommon(e.word); shared {
				want, ok = "<en>"+en, true
			}
			want, english := strings.CutPrefix(strings.TrimSpace(want), "<en>")
			if !ok || !english {
				continue
			}
			got := strings.Join(convert(e.word, aligned[i]), "")
			a, b := reSound.FindAllString(got, -1), reSound.FindAllString(strings.ReplaceAll(want, " ", ""), -1)
			words++
			total += len(b)
			d, changes := distance(a, b)
			wrong += d
			if d == 0 {
				right++
			} else if d <= 3 {
				for _, c := range changes {
					swaps[c]++
					examples[c] = append(examples[c], e.word+" "+got+" "+want)
				}
			}
		}
		fmt.Printf("%d words, %.1f%% the same, %.1f%% of the sounds differ\n", words, 100*float64(right)/float64(words), 100*float64(wrong)/float64(total))
		if only {
			var keys [][2]string
			for c := range swaps {
				keys = append(keys, c)
			}
			slices.SortFunc(keys, func(a, b [2]string) int { return swaps[b] - swaps[a] })
			for _, c := range keys[:min(len(keys), *top)] {
				fmt.Printf("%5d %s > %s:", swaps[c], c[0], c[1])
				for range 5 {
					fmt.Printf(" [%s]", examples[c][r.IntN(len(examples[c]))])
				}
				fmt.Println()
			}
		}
	}
}

// distance counts the sounds to change to get from a to b, and says which.
func distance(a, b []string) (int, [][2]string) {
	table := make([][]int, len(a)+1)
	for i := range table {
		table[i] = make([]int, len(b)+1)
		for j := range table[i] {
			switch {
			case i == 0:
				table[i][j] = j
			case j == 0:
				table[i][j] = i
			default:
				swap := table[i-1][j-1]
				if a[i-1] != b[j-1] {
					swap++
				}
				table[i][j] = min(table[i-1][j]+1, table[i][j-1]+1, swap)
			}
		}
	}
	var changes [][2]string
	for i, j := len(a), len(b); i > 0 || j > 0; {
		switch {
		case i > 0 && j > 0 && a[i-1] == b[j-1] && table[i][j] == table[i-1][j-1]:
			i, j = i-1, j-1
		case i > 0 && j > 0 && table[i][j] == table[i-1][j-1]+1:
			changes = append(changes, [2]string{a[i-1], b[j-1]})
			i, j = i-1, j-1
		case i > 0 && table[i][j] == table[i-1][j]+1:
			changes = append(changes, [2]string{a[i-1], "-"})
			i--
		default:
			changes = append(changes, [2]string{"-", b[j-1]})
			j--
		}
	}
	return table[len(a)][len(b)], changes
}

// units joins the letters of a word with their sounds.
func units(word string, pieces []piece) []unit {
	var us []unit
	for i, sounds := range convert(word, pieces) {
		us = append(us, unit{pieces[i].letters, pronounce.Encode(sounds)})
	}
	return us
}

// loose takes away differences that are a matter of how one writes sounds down.
var loose = strings.NewReplacer("ˈ", "", "ˌ", "", " ", "", "iə", "ɪ", "ᵻ", "ɪ", "ɐ", "ə", "ɾ", "t", "ʔ", "t", "ʌ", "ə", "ɚɹ", "əɹ", "ɚ", "əɹ",
	"ɜːɹ", "əɹ", "ɜː", "əɹ", "ɹɹ", "ɹ", "ɔː", "ɑ", "ɑː", "ɑ", "ɔ", "ɑ", "n̩", "ən", "ː", "")

// checkGuess learns without 1,500 words that sea-g2p has and 1,500 that it lacks, and
// compares the guesses for them with CMUdict.
func checkGuess(path string, entries []entry, aligned [][]piece) {
	dict, err := g2p.OpenDict(path)
	if err != nil {
		log.Fatal(err)
	}
	r := rand.New(rand.NewPCG(3, 4))
	var tests [2][]int
	out := map[int]bool{}
	for _, i := range r.Perm(len(entries)) {
		e := entries[i]
		_, known := dict.LookupMerged(e.word)
		_, _, shared := dict.LookupCommon(e.word)
		if set := &tests[map[bool]int{true: 0, false: 1}[known || shared]]; len(e.word) > 2 && len(*set) < 1500 {
			*set = append(*set, i)
			out[i] = true
		}
	}
	var words [][]unit
	for i, e := range entries {
		if !out[i] && aligned[i] != nil && len(e.word) > 1 {
			words = append(words, units(e.word, aligned[i]))
		}
	}
	data := learn(words)
	model, err := pronounce.ParseModel(string(data))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("model of %.1f MB\n", float64(len(data))/1e6)
	for k, set := range tests {
		right, wrong, total := 0, 0, 0
		start := time.Now()
		guesses := make([]string, len(set))
		letters := 0
		for n, i := range set {
			guesses[n] = model.Guess(entries[i].word)
			letters += len(entries[i].word)
		}
		took := time.Since(start) / time.Duration(letters)
		for n, i := range set {
			e := entries[i]
			got := reSound.FindAllString(loose.Replace(guesses[n]), -1)
			best, size := 99, 0
			for _, phones := range e.readings {
				pieces := align(&entry{word: e.word, phones: phones}, lastCost)
				want := reSound.FindAllString(loose.Replace(strings.Join(convert(e.word, pieces), "")), -1)
				if size == 0 {
					size = len(want)
				}
				if d, _ := distance(got, want); d < best {
					best = d
				}
			}
			total += size
			wrong += best
			if best == 0 {
				right++
			} else if n%60 == 0 {
				fmt.Println("   ", e.word, guesses[n], strings.Join(convert(e.word, aligned[i]), ""))
			}
		}
		fmt.Printf("%s: %.1f%% of the words right, %.1f%% of the sounds wrong, %v a letter\n", []string{"known to sea-g2p", "unknown to it"}[k],
			100*float64(right)/float64(len(set)), 100*float64(wrong)/float64(total), took)
	}
}
