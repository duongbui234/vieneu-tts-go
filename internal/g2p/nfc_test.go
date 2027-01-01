package g2p

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"unicode"
	"unicode/utf8"
)

func TestNFC(t *testing.T) {
	for _, tc := range []struct{ name, in, want string }{
		{"nothing", "", ""},
		{"NFC", "\u0110\u01b0\u1eddng \u0111\u1ebfn Hu\u1ebf, “\u1ea9m” 80 \u00b0C", "\u0110\u01b0\u1eddng \u0111\u1ebfn Hu\u1ebf, “\u1ea9m” 80 \u00b0C"},
		{"NFD", "\u0110u\u031bo\u031b\u0300ng a\u0302\u0309m", "\u0110\u01b0\u1eddng \u1ea9m"},
		{"half composed", "e\u0323\u0302 \u1eb9\u0302 \u00ea\u0323", "\u1ec7 \u1ec7 \u1ec7"},
		{"two marks above", "a\u0302\u0301 a\u0301\u0302", "\u1ea5 \u00e1\u0302"},
		{"a mark that does not fit", "x\u0301 \u0111\u0301", "x\u0301 \u0111\u0301"},
		{"a mark first", "\u0301a", "\u0301a"},
		{"a mark after a composed letter", "\u1ebf\u0323", "\u1ec7\u0301"},
		{"one character for another", "\u212b \u2126 \uf900", "\u00c5 \u03a9 \u8c48"},
		{"never composed", "\u0958 \u0915\u093c", "\u0915\u093c \u0915\u093c"},
		{"Korean", "\u1112\u1161\u11ab\u1100\u1173\u11af \u1100\u1161\u11a8 \uac00\u11a8", "\ud55c\uae00 \uac01 \uac01"},
	} {
		if got := nfc(tc.in); got != tc.want {
			t.Errorf("%s: %+q, want %+q", tc.name, got, tc.want)
		}
	}
	if n := testing.AllocsPerRun(10, func() { nfc(plainSentence) }); n != 0 {
		t.Errorf("%v allocations for text in NFC", n)
	}
}

// TestNFCGolden has random strings of marks, letters and Korean, and what the
// crate unicode-normalization makes of them.
func TestNFCGolden(t *testing.T) {
	data, err := os.ReadFile(filepath.Join("testdata", "nfc_golden.tsv"))
	if err != nil {
		t.Fatal(err)
	}
	text := func(hex string) string {
		var out []rune
		for f := range strings.FieldsSeq(hex) {
			r, err := strconv.ParseInt(f, 16, 32)
			if err != nil {
				t.Fatal(err)
			}
			out = append(out, rune(r))
		}
		return string(out)
	}
	n := 0
	for line := range strings.Lines(string(data)) {
		n++
		in, want, _ := strings.Cut(line, "\t")
		if got := nfc(text(in)); got != text(want) {
			t.Errorf("%s: %U, want %s", in, []rune(got), want)
		}
		if got := nfc(text(want)); got != text(want) {
			t.Errorf("%s changes again: %U", want, []rune(got))
		}
	}
	if n < 300 {
		t.Errorf("%d cases", n)
	}
}

// TestNFCOfEveryCharacter compares NFD and NFC of each character with the crate,
// as a hash.
func TestNFCOfEveryCharacter(t *testing.T) {
	h := sha256.New()
	hexOf := func(rs []rune) string { return strings.Trim(fmt.Sprintf("%x", rs), "[]") }
	var line []byte
	for r := range rune(unicode.MaxRune + 1) {
		if !utf8.ValidRune(r) {
			continue
		}
		line = append(strconv.AppendInt(line[:0], int64(r), 16), '\t')
		nfd, composed := decompose(nil, r), nfc(string(r))
		if len(nfd) == 1 && nfd[0] == r && composed == string(r) {
			line = append(strconv.AppendInt(line, int64(r), 16), '\t')
			line = append(strconv.AppendInt(line, int64(r), 16), '\n')
		} else {
			line = fmt.Appendf(line, "%s\t%s\n", hexOf(nfd), hexOf([]rune(composed)))
		}
		h.Write(line)
	}
	const want = "8785d621b8cb073733d727cc83df0c08f7ba885520ca7ae5073ec2c5db972488"
	if got := hex.EncodeToString(h.Sum(nil)); got != want {
		t.Errorf("hash %s, want %s", got, want)
	}
}

// TestNFCOfManyMarks would take minutes if marks were sorted by swapping
// neighbors.
func TestNFCOfManyMarks(t *testing.T) {
	const n = 200_000
	got := nfc("a" + strings.Repeat("\u0301\u0323\u0300", n))
	if want := "ạ" + strings.Repeat("\u0323", n-1) + strings.Repeat("\u0301\u0300", n); got != want {
		t.Error("the marks are not sorted by class")
	}
}
