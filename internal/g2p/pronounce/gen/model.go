package main

import (
	"cmp"
	"encoding/binary"
	"math"
	"slices"
	"strings"

	"github.com/duongbui234/vieneu-tts-go/internal/g2p/pronounce"
)

// A unit is one or two letters with the sounds that they stand for, as bytes.
type unit struct{ letters, sounds string }

var (
	wordStart = unit{"", "<"}
	wordEnd   = unit{"", ">"}
)

// discount is what is taken off each count for what was not seen.
const discount = 0.7

// minCount is how often a unit must occur, or it is a mistake of the dictionary or of the
// alignment.
const minCount = 3

// minContext is how often a context of four units must occur.
const minContext = 2

type gram [pronounce.Orders]uint16 // filled up with zeros

// learn makes a model of words in units. See pronounce.Model for the format.
func learn(words [][]unit) []byte {
	counts := map[unit]int{}
	for _, w := range words {
		for _, u := range w {
			counts[u]++
		}
	}
	units := []unit{wordStart, wordEnd}
	for u, n := range counts {
		if n >= minCount {
			units = append(units, u)
		}
	}
	slices.SortFunc(units[2:], func(a, b unit) int {
		return cmp.Or(strings.Compare(a.letters, b.letters), strings.Compare(a.sounds, b.sounds))
	})
	ids := map[unit]uint16{}
	for i, u := range units {
		ids[u] = uint16(i)
	}

	// How often each row of up to five units occurs.
	var rows [pronounce.Orders + 1]map[gram]int
	for n := range rows {
		rows[n] = map[gram]int{}
	}
words:
	for _, w := range words {
		row := []uint16{ids[wordStart]}
		for _, u := range w {
			id, ok := ids[u]
			if !ok {
				continue words
			}
			row = append(row, id)
		}
		row = append(row, ids[wordEnd])
		for i := range row {
			for n := 1; n <= pronounce.Orders && n <= i+1; n++ {
				var g gram
				copy(g[:], row[i+1-n:i+1])
				rows[n][g]++
			}
		}
	}
	// A long context that came only once says little that a shorter one does not.
	contexts := map[gram]int{}
	for g, c := range rows[pronounce.Orders] {
		g[pronounce.Orders-1] = 0
		contexts[g] += c
	}
	for g := range rows[pronounce.Orders] {
		context := g
		context[pronounce.Orders-1] = 0
		if contexts[context] < minContext {
			delete(rows[pronounce.Orders], g)
		}
	}
	// What follows each row.
	type following struct{ total, kinds int }
	var after [pronounce.Orders]map[gram]following
	for n := range after {
		after[n] = map[gram]following{}
		for g, c := range rows[n+1] {
			if n == 0 && g[0] == ids[wordStart] {
				continue
			}
			context := g
			context[n] = 0
			f := after[n][context]
			after[n][context] = following{f.total + c, f.kinds + 1}
		}
	}
	cost := func(p float64) byte { return byte(max(0, min(255, math.Round(-math.Log(p)*pronounce.CostSteps)))) }
	var probability func(g gram, n int) float64
	probability = func(g gram, n int) float64 {
		if n == 0 {
			return 1 / float64(len(units))
		}
		context, shorter := g, gram{}
		context[n-1] = 0
		copy(shorter[:], g[1:n])
		f := after[n-1][context]
		lower := probability(shorter, n-1)
		if f.total == 0 {
			return lower
		}
		return max(float64(rows[n][g])-discount, 0)/float64(f.total) + discount*float64(f.kinds)/float64(f.total)*lower
	}

	out := binary.LittleEndian.AppendUint32(nil, uint32(len(units)))
	var sorted [pronounce.Orders + 1][]gram
	for n := 1; n <= pronounce.Orders; n++ {
		for g := range rows[n] {
			sorted[n] = append(sorted[n], g)
		}
		slices.SortFunc(sorted[n], func(a, b gram) int { return slices.Compare(a[:], b[:]) })
		out = binary.LittleEndian.AppendUint32(out, uint32(len(sorted[n])))
	}
	for i, u := range units {
		sounds := u.sounds
		if i < 2 {
			sounds = ""
		}
		out = append(append(out, byte(len(u.letters))), u.letters...)
		out = append(append(out, byte(len(sounds))), sounds...)
	}
	for n := 1; n <= pronounce.Orders; n++ {
		for _, g := range sorted[n] {
			out = binary.LittleEndian.AppendUint16(out, g[n-1])
		}
		for _, g := range sorted[n] {
			out = append(out, cost(probability(g, n)))
		}
		if n == pronounce.Orders {
			break
		}
		for _, g := range sorted[n] {
			c := byte(0)
			if f := after[n][g]; f.total > 0 {
				c = cost(discount * float64(f.kinds) / float64(f.total))
			}
			out = append(out, c)
		}
		at := 0
		for _, g := range sorted[n] {
			for at < len(sorted[n+1]) && slices.Compare(sorted[n+1][at][:n], g[:n]) < 0 {
				at++
			}
			out = binary.LittleEndian.AppendUint32(out, uint32(at))
		}
		out = binary.LittleEndian.AppendUint32(out, uint32(len(sorted[n+1])))
	}
	return out
}
