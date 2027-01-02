package main

import (
	"encoding/binary"

	"github.com/duongbui234/vieneu-tts-go/internal/g2p/pronounce"
)

// pack writes a dictionary, which must be sorted. See package pronounce for the format.
func pack(words [][2]string) []byte {
	var blocks []byte
	var starts []uint32
	appendPart := func(before, now string) {
		keep := 0
		for keep < len(before) && keep < len(now) && before[keep] == now[keep] {
			keep++
		}
		rest := now[keep:]
		blocks = append(blocks, byte(min(keep, 15)<<4|min(len(rest), 15)))
		for _, n := range []int{keep, len(rest)} {
			if n >= 15 {
				blocks = append(blocks, byte(n-15))
			}
		}
		blocks = append(blocks, rest...)
	}
	var before [2]string
	for i, w := range words {
		if i%pronounce.BlockSize == 0 {
			starts = append(starts, uint32(len(blocks)))
			before = [2]string{}
		}
		appendPart(before[0], w[0])
		appendPart(before[1], w[1])
		before = w
	}
	out := binary.LittleEndian.AppendUint32(nil, uint32(len(starts)))
	for _, at := range starts {
		out = binary.LittleEndian.AppendUint32(out, at+uint32(4*(1+len(starts))))
	}
	return append(out, blocks...)
}
