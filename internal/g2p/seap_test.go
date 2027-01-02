package g2p

import (
	"encoding/binary"
	"errors"
	"io/fs"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime/debug"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/duongbui234/vieneu-tts-go/internal/assets"
)

// seapFile makes a dictionary. The rows are words, which must be sorted, with
// their phonemes.
func seapFile(version uint32, merged [][2]string, common [][3]string) []byte {
	base := 32
	if version == 2 {
		base = 48
	}
	var pool []byte
	var offsets, mergedTable, commonTable []uint32
	id := func(s string) uint32 {
		offsets = append(offsets, uint32(len(pool)))
		pool = append(append(pool, s...), 0)
		return uint32(len(offsets) - 1)
	}
	for _, row := range merged {
		mergedTable = append(mergedTable, id(row[0]), id(row[1]))
	}
	for _, row := range common {
		commonTable = append(commonTable, id(row[0]), id(row[1]), id(row[2]))
	}
	for (base+len(pool))%4 != 0 {
		pool = append(pool, 0)
	}
	header := make([]uint32, base/4)
	offsetsAt := base + len(pool)
	mergedAt := offsetsAt + 4*len(offsets)
	commonAt := mergedAt + 4*len(mergedTable)
	copy(header, []uint32{binary.LittleEndian.Uint32([]byte("SEAP")), version,
		uint32(len(offsets)), uint32(len(merged)), uint32(len(common)),
		uint32(offsetsAt), uint32(mergedAt), uint32(commonAt)})
	var out []byte
	for _, v := range header {
		out = binary.LittleEndian.AppendUint32(out, v)
	}
	out = append(out, pool...)
	for _, v := range slices.Concat(offsets, mergedTable, commonTable) {
		out = binary.LittleEndian.AppendUint32(out, v)
	}
	return out
}

var (
	someMerged = [][2]string{{"api", "<en>ˌeɪpˌiːˈaɪ"}, {"chào", "tʃˈaː2w"}, {"đủ", "ɗˈu4"}}
	someCommon = [][3]string{{"go", "ɣˈɔ", "ɡˈoʊ"}}
)

func writeFile(t *testing.T, data []byte) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "dict.bin")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestSEAPv2SyntheticDict(t *testing.T) {
	for version := uint32(1); version <= 2; version++ {
		d, err := OpenDict(writeFile(t, seapFile(version, someMerged, someCommon)))
		if err != nil {
			t.Fatal(err)
		}
		for _, row := range someMerged {
			if got, ok := d.LookupMerged(row[0]); !ok || got != row[1] {
				t.Errorf("version %d, %s: %q %v, want %q", version, row[0], got, ok, row[1])
			}
			if _, _, ok := d.LookupCommon(row[0]); ok {
				t.Errorf("version %d: %s is a common word", version, row[0])
			}
		}
		if vi, en, ok := d.LookupCommon("go"); !ok || vi != "ɣˈɔ" || en != "ɡˈoʊ" {
			t.Errorf("version %d: %q %q %v", version, vi, en, ok)
		}
		for _, word := range []string{"", "a", "apj", "zzz", "chà", "chàoo", "go", "go\x00", "đ", "\xff"} {
			if got, ok := d.LookupMerged(word); ok || got != "" {
				t.Errorf("version %d: %q is there: %q", version, word, got)
			}
		}
		if n := testing.AllocsPerRun(10, func() { d.LookupMerged("chào"); d.LookupCommon("go") }); n != 0 {
			t.Errorf("%v allocations", n)
		}
		if err := d.Close(); err != nil {
			t.Error(err)
		}
		if _, ok := d.LookupMerged("chào"); ok {
			t.Error("a closed dictionary finds a word")
		}
		if _, _, ok := d.LookupCommon("go"); ok {
			t.Error("a closed dictionary finds a common word")
		}
	}

	empty, err := parseDict(string(seapFile(2, nil, nil)))
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := empty.LookupMerged("a"); ok {
		t.Error("the empty dictionary has a word")
	}
	// As in sea-g2p, phonemes that are not UTF-8 count as none.
	d, err := parseDict(string(seapFile(1, [][2]string{{"a", "\xff"}}, nil)))
	if err != nil {
		t.Fatal(err)
	}
	if got, ok := d.LookupMerged("a"); !ok || got != "" {
		t.Errorf("phonemes that are not UTF-8: %q %v", got, ok)
	}
}

func TestDamagedDict(t *testing.T) {
	good := seapFile(2, someMerged, someCommon)
	le := binary.LittleEndian
	mergedAt := le.Uint32(good[24:])
	offsetsAt := le.Uint32(good[20:])
	for _, tc := range []struct {
		name, want string
		change     func(b []byte) []byte
	}{
		{"empty", "not a SEAP file", func(b []byte) []byte { return nil }},
		{"magic", "not a SEAP file", func(b []byte) []byte { b[0] = 's'; return b }},
		{"short", "not a SEAP file", func(b []byte) []byte { return b[:31] }},
		{"short version 2", "header is cut off", func(b []byte) []byte { return b[:47] }},
		{"version 0", "version 0 is not supported", func(b []byte) []byte { b[4] = 0; return b }},
		{"version 3", "version 3 is not supported", func(b []byte) []byte { b[4] = 3; return b }},
		{"cut off", "common table does not fit", func(b []byte) []byte { return b[:len(b)-1] }},
		{"many strings", "string table does not fit", func(b []byte) []byte { le.PutUint32(b[8:], 1<<32-1); return b }},
		{"many words", "merged table does not fit", func(b []byte) []byte { le.PutUint32(b[12:], 1<<30); return b }},
		{"many common words", "common table does not fit", func(b []byte) []byte { le.PutUint32(b[16:], 1<<31); return b }},
		{"strings far away", "string table does not fit", func(b []byte) []byte { le.PutUint32(b[20:], 1<<32-1); return b }},
		{"words far away", "merged table does not fit", func(b []byte) []byte { le.PutUint32(b[24:], 1<<32-4); return b }},
		{"words in the header", "merged table does not fit", func(b []byte) []byte { le.PutUint32(b[24:], 8); return b }},
		{"offset", "string 2 has no end", func(b []byte) []byte { le.PutUint32(b[offsetsAt+8:], 1<<32-1); return b }},
		{"offset at the end", "string 2 has no end", func(b []byte) []byte { le.PutUint32(b[offsetsAt+8:], uint32(len(b)-48)); return b }},
		{"word", "string 99 of 9", func(b []byte) []byte { le.PutUint32(b[mergedAt+8:], 99); return b }},
		{"phonemes", "string 9 of 9", func(b []byte) []byte { le.PutUint32(b[mergedAt+12:], 9); return b }},
	} {
		_, err := OpenDict(writeFile(t, tc.change(slices.Clone(good))))
		if err == nil || !strings.Contains(err.Error(), tc.want) || !strings.Contains(err.Error(), "dict.bin") {
			t.Errorf("%s: %v, want %q", tc.name, err, tc.want)
		}
	}
	if _, err := OpenDict(filepath.Join(t.TempDir(), "none")); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("no file: %v", err)
	}
	if _, err := OpenDict(t.TempDir()); err == nil {
		t.Error("a directory is a dictionary")
	}

	// Whatever opens must not panic.
	rng := rand.New(rand.NewPCG(3, 4))
	opened := 0
	for range 20_000 {
		b := slices.Clone(good)
		for range 1 + rng.IntN(3) {
			b[4+rng.IntN(len(b)-4)] = byte(rng.Uint32() >> rng.IntN(9))
		}
		if d, err := parseDict(string(b[:len(b)-rng.IntN(2)*rng.IntN(len(b))])); err == nil {
			opened++
			for _, word := range []string{"", "api", "chào", "go", "đủ", "z"} {
				d.LookupMerged(word)
				d.LookupCommon(word)
			}
		}
	}
	if opened < 1000 {
		t.Errorf("only %d damaged files opened", opened)
	}
}

// parseDict makes a dictionary of the data of a file.
func parseDict(data string) (*Dict, error) {
	l, err := parseSeap(data)
	if err != nil {
		return nil, err
	}
	return &Dict{l}, nil
}

const needDict = "no real dictionary: set VIENEU_TEST_G2P_DICT, or put it at .scratch/vieneu-app/engine/sea_g2p.bin or in the cache; go test shows this only with -v"

// raceEnabled reports whether the race detector is on. It makes this package some
// ten times slower.
var raceEnabled = sync.OnceValue(func() bool {
	info, _ := debug.ReadBuildInfo()
	return info != nil && slices.Contains(info.Settings, debug.BuildSetting{Key: "-race", Value: "true"})
})

// realDictPath returns the path of the real dictionary, or skips the test.
func realDictPath(t testing.TB) string {
	t.Helper()
	path := os.Getenv("VIENEU_TEST_G2P_DICT")
	for _, dir := range []string{filepath.Join("..", "..", ".scratch", "vieneu-app", "engine"), assets.DefaultHome()} {
		if path != "" || dir == "" {
			continue
		}
		if p := filepath.Join(dir, "sea_g2p.bin"); exists(p) {
			path = p
		}
	}
	if path == "" {
		t.Skip(needDict)
	}
	t.Logf("dictionary: %s", path)
	return path
}

func exists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}

func TestRealDict(t *testing.T) {
	d, err := OpenDict(realDictPath(t))
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	// As sea-g2p v0.13.1 looks them up.
	for word, want := range map[string]string{"công": "kˈoŋ", "chạy": "tʃˈa6j", "đủ": "ɗˈu4", "model": "<en>mˈɑːdəl"} {
		if got, ok := d.LookupMerged(word); !ok || got != want {
			t.Errorf("%s: %q %v, want %q", word, got, ok, want)
		}
	}
	for word, want := range map[string][2]string{"go": {"ɣˈɔ", "ɡˈoʊ"}, "ban": {"bˈaːn", "bˈæn"}, "can": {"kˈaːn", "kˈæn"}} {
		if vi, en, ok := d.LookupCommon(word); !ok || vi != want[0] || en != want[1] {
			t.Errorf("%s: %q %q %v, want %q", word, vi, en, ok, want)
		}
	}

	// Every word must be found, which also shows that the tables are sorted.
	step := 1
	if raceEnabled() {
		step = 97
	}
	l := d.lexicon.(*seapLexicon)
	rows := len(l.merged) / mergedRow
	if rows < 1_000_000 || len(l.common) == 0 {
		t.Errorf("%d merged words, %d bytes of common ones", rows, len(l.common))
	}
	for i := 0; i < rows; i += step {
		row := l.merged[i*mergedRow:][:mergedRow]
		if got, ok := d.LookupMerged(l.text(row, 0)); !ok || got != l.text(row, 4) {
			t.Fatalf("%q: %q %v, want %q", l.text(row, 0), got, ok, l.text(row, 4))
		}
	}
	for i := 0; i < len(l.common); i += commonRow {
		row := l.common[i:][:commonRow]
		if vi, en, ok := d.LookupCommon(l.text(row, 0)); !ok || vi != l.text(row, 4) || en != l.text(row, 8) {
			t.Fatalf("%q: %q %q %v, want %q %q", l.text(row, 0), vi, en, ok, l.text(row, 4), l.text(row, 8))
		}
	}
}

func BenchmarkOpenDict(b *testing.B) {
	path := realDictPath(b)
	for b.Loop() {
		d, err := OpenDict(path)
		if err != nil {
			b.Fatal(err)
		}
		d.Close()
	}
}

func BenchmarkLookup(b *testing.B) {
	d, err := OpenDict(realDictPath(b))
	if err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	for b.Loop() {
		d.LookupMerged("nghiêng")
	}
}
