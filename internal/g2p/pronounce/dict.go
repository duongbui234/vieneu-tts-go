// Package pronounce knows how English words sound: from a dictionary of 125,000 words made
// of CMUdict, and by a guess for all others. The program in gen writes its data.
package pronounce

import (
	_ "embed"
	"strings"
)

// The dictionary is sorted by word and cut into blocks of BlockSize words. The data has
// the number of blocks and where each of them starts (uint32 each), and then the blocks.
// A word in it takes what it shares with the one before it in the block, as two numbers:
//
//	how many letters to keep, how many follow, and those
//	how many sounds to keep, how many follow, and those (see Sounds)
//
// Two such numbers are the halves of a byte. 15 is a number of at least that size, whose
// rest is in a byte of its own.
//
//go:embed dict.bin
var dictData string

// BlockSize is how many words are in a block.
const BlockSize = 32

// Lookup returns how a word in lower-case letters sounds.
func Lookup(word string) (phonemes string, ok bool) {
	var b strings.Builder
	find(word, func(w, sounds []byte) bool {
		if ok = string(w) == word; ok {
			write(&b, string(sounds))
		}
		return false
	})
	return b.String(), ok
}

// find calls yield with the words from the first one on that does not come before word,
// until yield returns false. The bytes are only good until then.
func find(word string, yield func(word, sounds []byte) bool) {
	blocks := int(u32(dictData, 0))
	start := func(block int) int { return int(u32(dictData, 1+block)) }
	// The first word of a block is there as a whole. Find the last block that starts at
	// or before word.
	lo, hi := 0, blocks
	for lo < hi {
		mid := (lo + hi) / 2
		r := reader(dictData[start(mid):])
		_, n := r.numbers()
		if string(r[:n]) <= word {
			lo = mid + 1
		} else {
			hi = mid
		}
	}
	var w, sounds [64]byte
	current, heard := w[:0], sounds[:0]
	for block := max(lo-1, 0); block < blocks; block++ {
		r := reader(dictData[start(block):])
		if block+1 < blocks {
			r = r[:start(block+1)-start(block)]
		}
		for len(r) > 0 {
			keep, n := r.numbers()
			current = append(current[:keep], r.take(n)...)
			keep, n = r.numbers()
			heard = append(heard[:keep], r.take(n)...)
			if string(current) >= word && !yield(current, heard) {
				return
			}
		}
	}
}

type reader string

func (r *reader) take(n int) reader {
	part := (*r)[:n]
	*r = (*r)[n:]
	return part
}

func (r *reader) numbers() (keep, n int) {
	both := (*r)[0]
	*r = (*r)[1:]
	keep, n = int(both>>4), int(both&15)
	for _, x := range []*int{&keep, &n} {
		if *x == 15 {
			*x += int((*r)[0])
			*r = (*r)[1:]
		}
	}
	return keep, n
}
