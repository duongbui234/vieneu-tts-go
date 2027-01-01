package vieneu

import (
	"errors"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
)

func testStore(t testing.TB) *voiceStore {
	t.Helper()
	home := t.TempDir()
	s := &voiceStore{presets: filepath.Join(home, "voices"), custom: filepath.Join(home, "custom-voices")}
	if err := os.Mkdir(s.presets, 0o700); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"xuan_vinh", "doan_trang"} {
		if err := writeVoice(filepath.Join(s.presets, name), tinyVoice(name)); err != nil {
			t.Fatal(err)
		}
	}
	return s
}

func wantNames(t *testing.T, s *voiceStore, want ...VoiceInfo) {
	t.Helper()
	got, err := s.list()
	if err != nil || !slices.Equal(got, want) {
		t.Errorf("voices %v, want %v, error %v", got, want, err)
	}
}

func TestVoiceNameValidationAndSaveLoad(t *testing.T) {
	s := testStore(t)
	presets := []VoiceInfo{{"doan_trang", false}, {"xuan_vinh", false}}
	wantNames(t, s, presets...)

	v := tinyVoice("x")
	v.SpeakerEmb[0], v.SpeakerEmb[1], v.SpeakerEmb[2] = maxEmbedding, math.SmallestNonzeroFloat32, 1.0/3
	for _, name := range []string{"my_voice-1", "A", strings.Repeat("x", 64)} {
		if err := s.save(name, v); err != nil {
			t.Errorf("%q: %v", name, err)
		}
		got, err := s.load(name)
		if want := (&Voice{name, v.RefCodes, v.SpeakerEmb, true}); err != nil || !reflect.DeepEqual(got, want) {
			t.Errorf("%q: got %v, error %v", name, got, err)
		}
	}
	for _, name := range []string{
		"../evil", "a/b", "", ".hidden", "..", ".", `a\b`, "a b", "giọng", "a\n", "a\x00", strings.Repeat("x", 65), "/etc", "C:x",
	} {
		if err := s.save(name, v); !errors.Is(err, ErrInvalidInput) || !strings.Contains(err.Error(), "name") {
			t.Errorf("saved as %q, error %v", name, err)
		}
		if _, err := s.load(name); !errors.Is(err, ErrUnknownVoice) {
			t.Errorf("load %q: %v", name, err)
		}
		if err := s.delete(name); !errors.Is(err, ErrUnknownVoice) {
			t.Errorf("delete %q: %v", name, err)
		}
	}

	// Another voice under the same name leaves nothing of the old one.
	w := tinyVoice("w")
	if err := s.save("A", w); err != nil {
		t.Fatal(err)
	}
	if got, err := s.load("A"); err != nil || !reflect.DeepEqual(got.RefCodes, w.RefCodes) || !slices.Equal(got.SpeakerEmb, w.SpeakerEmb) {
		t.Errorf("after replacing it: error %v, or other values", err)
	}
	entries, err := os.ReadDir(s.custom)
	if err != nil || len(entries) != 3 {
		t.Errorf("%d entries in the directory, want 3, error %v", len(entries), err)
	}

	for _, name := range []string{"a", "xuan_vinh", "Xuan_Vinh"} {
		if err := s.save(name, v); !errors.Is(err, ErrInvalidInput) {
			t.Errorf("saved as %q beside A and xuan_vinh, error %v", name, err)
		}
	}
	for _, name := range []string{"a", "XUAN_VINH"} {
		if _, err := s.load(name); !errors.Is(err, ErrUnknownVoice) {
			t.Errorf("load %q: %v", name, err)
		}
	}

	wantNames(t, s, append(presets, VoiceInfo{"A", true}, VoiceInfo{"my_voice-1", true}, VoiceInfo{strings.Repeat("x", 64), true})...)
	if err := s.delete("A"); err != nil {
		t.Error(err)
	}
	if err := s.delete("A"); !errors.Is(err, ErrUnknownVoice) {
		t.Errorf("deleted twice: %v", err)
	}
	if err := s.delete("xuan_vinh"); !errors.Is(err, ErrInvalidInput) || errors.Is(err, ErrUnknownVoice) {
		t.Errorf("delete a preset voice: %v", err)
	}
	if _, err := s.load("xuan_vinh"); err != nil {
		t.Error(err)
	}
}

func TestUnusableVoicesAreNotSaved(t *testing.T) {
	s := testStore(t)
	for name, change := range map[string]func(v *Voice){
		"no codes":       func(v *Voice) { v.RefCodes = nil },
		"many codes":     func(v *Voice) { v.RefCodes = make([][16]int32, maxRefFrames+1) },
		"a large code":   func(v *Voice) { v.RefCodes[9][15] = 1024 },
		"a negative one": func(v *Voice) { v.RefCodes[0][0] = -1 },
		"no embedding":   func(v *Voice) { v.SpeakerEmb = nil },
		"a short one":    func(v *Voice) { v.SpeakerEmb = v.SpeakerEmb[:191] },
		"NaN":            func(v *Voice) { v.SpeakerEmb[7] = float32(math.NaN()) },
		"infinity":       func(v *Voice) { v.SpeakerEmb[7] = float32(math.Inf(1)) },
		"a huge value":   func(v *Voice) { v.SpeakerEmb[7] = -3e38 },
		"zeros":          func(v *Voice) { clear(v.SpeakerEmb) },
	} {
		v := tinyVoice("x")
		change(v)
		if err := s.save("x", v); !errors.Is(err, ErrInvalidInput) {
			t.Errorf("%s: saved, or error %v", name, err)
		}
	}
	if err := s.save("x", nil); !errors.Is(err, ErrInvalidInput) || !strings.HasPrefix(err.Error(), "vieneu: ") {
		t.Errorf("no voice: error %v", err)
	}
	wantNames(t, s, VoiceInfo{"doan_trang", false}, VoiceInfo{"xuan_vinh", false})
}

func TestVoiceFiles(t *testing.T) {
	frame := strings.TrimSuffix(strings.Repeat("7 ", 16), " ")
	emb := strings.Repeat("0.5\n", embeddingSize)
	for name, c := range map[string]struct {
		codes, emb string
		want       string // in the error, or "" if the voice is fine
	}{
		"fine":               {frame + "\n", emb, ""},
		"other separators":   {"\n" + strings.ReplaceAll(frame, " ", ", ") + "\r\n\n" + strings.ReplaceAll(frame, " ", "\t"), strings.ReplaceAll(emb, "\n", ","), ""},
		"15 codes":           {frame + "\n" + frame[2:], emb, refCodesFile + ":2"},
		"a word":             {strings.Replace(frame, "7", "x", 1), emb, refCodesFile + ":1"},
		"a huge code":        {strings.Replace(frame, "7", "99999999999", 1), emb, refCodesFile + ":1"},
		"a code of 1024":     {strings.Replace(frame, "7", "1024", 1), emb, "1024"},
		"no codes":           {"", emb, "0 frames"},
		"too many frames":    {strings.Repeat(frame+"\n", 126), emb, refCodesFile + ":126"},
		"a huge file":        {strings.Repeat("\n", maxVoiceFile+1), emb, "larger than"},
		"193 values":         {frame, emb + "1", "193 values"},
		"NaN in the values":  {frame, strings.Replace(emb, "0.5", "nan", 1), "NaN"},
		"no number":          {frame, emb + "?", speakerEmbFile + ":193"},
		"too large a number": {frame, strings.Replace(emb, "0.5", "1e39", 1), speakerEmbFile + ":1"},
	} {
		dir := t.TempDir()
		voice := filepath.Join(dir, "x")
		if err := errors.Join(
			os.Mkdir(voice, 0o700),
			os.WriteFile(filepath.Join(voice, refCodesFile), []byte(c.codes), 0o600),
			os.WriteFile(filepath.Join(voice, speakerEmbFile), []byte(c.emb), 0o600),
		); err != nil {
			t.Fatal(err)
		}
		v, err := readVoice(dir, "x", true)
		if c.want == "" {
			if err != nil || len(v.RefCodes) == 0 || v.SpeakerEmb[191] != 0.5 {
				t.Errorf("%s: error %v", name, err)
			}
		} else if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: error %v, want one about %q", name, err, c.want)
		}
	}
}

func TestListLeavesOutStrayFiles(t *testing.T) {
	s := testStore(t)
	if err := s.save("mine", tinyVoice("x")); err != nil {
		t.Fatal(err)
	}
	if err := errors.Join(
		os.WriteFile(filepath.Join(s.custom, "file"), nil, 0o600),
		os.Mkdir(filepath.Join(s.custom, "empty"), 0o700),
		writeVoice(filepath.Join(s.custom, ".tmp-1"), tinyVoice("x")),
		writeVoice(filepath.Join(s.presets, "with space"), tinyVoice("x")),
		os.Remove(filepath.Join(s.presets, "doan_trang", speakerEmbFile)),
	); err != nil {
		t.Fatal(err)
	}
	wantNames(t, s, VoiceInfo{"xuan_vinh", false}, VoiceInfo{"mine", true})
	// Who asks for such a voice learns what is wrong with it.
	if _, err := s.load("doan_trang"); err == nil || !strings.Contains(err.Error(), speakerEmbFile) {
		t.Errorf("a voice without a file: %v", err)
	}
}

func TestPaddedFrameIsLeftOut(t *testing.T) {
	v := tinyVoice("x")
	if got := v.prompt(); len(got) != 10 {
		t.Errorf("%d frames, want all 10", len(got))
	}
	v.RefCodes[9][0] = padCode
	if got := v.prompt(); len(got) != 9 {
		t.Errorf("%d frames, want 9 without the padded one", len(got))
	}
	v.RefCodes = v.RefCodes[9:]
	if got := v.prompt(); len(got) != 1 {
		t.Errorf("%d frames, want the only one", len(got))
	}
}
