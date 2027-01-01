package g2p

import (
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
	"unicode/utf8"
)

// Dict is the phoneme dictionary of sea-g2p, a file in its "SEAP" format, version
// 1 or 2. All numbers are little-endian uint32, and a string is its number in the
// table of string offsets:
//
//	0   "SEAP", version
//	8   how many strings, merged words and common words there are
//	20  where the string offsets, the merged and the common table start
//	32  version 2: how many language sections there are, and where; then 48 is
//	    the start of the strings, which are UTF-8 and end with a zero byte
//
// A merged word has one reading: pairs of word and phonemes. A common word is both
// Vietnamese and English: word, Vietnamese and English phonemes. Both tables are
// sorted by word. The language sections hold Thai and Indonesian, which this
// package does not read.
//
// It is safe for concurrent use, except Close.
type Dict struct {
	data           string // the whole file
	pool           string // the strings, and all that follows them
	offsets        string // the table of string offsets
	merged, common string // the tables
}

const (
	mergedRow = 8
	commonRow = 12
)

// OpenDict reads the dictionary at path. It checks all that a lookup relies on, so
// a damaged file is an error here and never a panic later.
func OpenDict(path string) (*Dict, error) {
	d, err := readDict(path)
	if err != nil {
		return nil, fmt.Errorf("g2p: dictionary %s: %w", path, err)
	}
	return d, nil
}

func readDict(path string) (*Dict, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	// As a string, so that a lookup can return parts of it without a copy.
	var b strings.Builder
	if info, err := f.Stat(); err == nil && info.Mode().IsRegular() {
		b.Grow(int(info.Size()))
	}
	if _, err := io.Copy(&b, f); err != nil {
		return nil, err
	}
	return parseDict(b.String())
}

func parseDict(data string) (*Dict, error) {
	if len(data) < 32 || data[:4] != "SEAP" {
		return nil, errors.New("not a SEAP file")
	}
	base := 32
	switch version := u32(data, 4); version {
	case 1:
	case 2:
		if base = 48; len(data) < base {
			return nil, errors.New("the header is cut off")
		}
	default:
		return nil, fmt.Errorf("SEAP version %d is not supported", version)
	}
	d := &Dict{data: data, pool: data[base:]}
	for _, t := range []struct {
		name              string
		table             *string
		count, start, row int
	}{
		{"string", &d.offsets, 8, 20, 4},
		{"merged", &d.merged, 12, 24, mergedRow},
		{"common", &d.common, 16, 28, commonRow},
	} {
		start, size := uint64(u32(data, t.start)), uint64(u32(data, t.count))*uint64(t.row)
		if size > 0 && start < uint64(base) || start+size > uint64(len(data)) {
			return nil, fmt.Errorf("the %s table does not fit in the file", t.name)
		}
		*t.table = data[min(start, uint64(len(data))):][:size]
	}

	end := strings.LastIndexByte(d.pool, 0)
	for i := 0; i < len(d.offsets); i += 4 {
		if int64(u32(d.offsets, i)) > int64(end) {
			return nil, fmt.Errorf("string %d has no end in the file", i/4)
		}
	}
	for _, table := range []string{d.merged, d.common} {
		for i := 0; i < len(table); i += 4 {
			if id := u32(table, i); uint64(id) >= uint64(len(d.offsets)/4) {
				return nil, fmt.Errorf("a word refers to string %d of %d", id, len(d.offsets)/4)
			}
		}
	}
	return d, nil
}

func u32(s string, at int) uint32 {
	s = s[at : at+4]
	return uint32(s[0]) | uint32(s[1])<<8 | uint32(s[2])<<16 | uint32(s[3])<<24
}

// Close lets go of the file. The dictionary is empty after that.
func (d *Dict) Close() error {
	*d = Dict{}
	return nil
}

// LookupMerged returns the phonemes of a word with one reading. Words are in lower
// case.
func (d *Dict) LookupMerged(word string) (phonemes string, ok bool) {
	row, ok := d.search(d.merged, mergedRow, word)
	if !ok {
		return "", false
	}
	return d.value(row, 4), true
}

// LookupCommon returns the Vietnamese and the English phonemes of a word of both
// languages.
func (d *Dict) LookupCommon(word string) (vi, en string, ok bool) {
	row, ok := d.search(d.common, commonRow, word)
	if !ok {
		return "", "", false
	}
	return d.value(row, 4), d.value(row, 8), true
}

// startsWord reports whether a word starts with prefix.
func (d *Dict) startsWord(prefix string) bool {
	for _, t := range []struct {
		rows string
		size int
	}{{d.merged, mergedRow}, {d.common, commonRow}} {
		if row, _ := d.search(t.rows, t.size, prefix); row != "" && strings.HasPrefix(d.text(row, 0), prefix) {
			return true
		}
	}
	return false
}

// search looks for word in a table with rows of size bytes. It returns the first row
// that does not come before word, or "", and whether that is the one of word.
func (d *Dict) search(table string, size int, word string) (row string, ok bool) {
	lo, hi := 0, len(table)/size
	for lo < hi {
		mid := (lo + hi) / 2
		row := table[mid*size:][:size]
		switch c := strings.Compare(d.text(row, 0), word); {
		case c == 0:
			return row, true
		case c < 0:
			lo = mid + 1
		default:
			hi = mid
		}
	}
	if lo == len(table)/size {
		return "", false
	}
	return table[lo*size:][:size], false
}

// text returns the string whose number is at byte i of row.
func (d *Dict) text(row string, i int) string {
	s := d.pool[u32(d.offsets, 4*int(u32(row, i))):]
	return s[:strings.IndexByte(s, 0)]
}

// value is text, or "" if it is not UTF-8, as in sea-g2p.
func (d *Dict) value(row string, i int) string {
	if s := d.text(row, i); utf8.ValidString(s) {
		return s
	}
	return ""
}
