package vieneu

import (
	"cmp"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
)

const (
	defaultVoice = "xuan_vinh"

	refCodesFile   = "ref_codes.txt"   // a line of 16 codes for each frame
	speakerEmbFile = "speaker.emb.txt" // the values of SpeakerEmb
	maxVoiceFile   = 64 << 10          // bytes, several times what a voice needs

	// What every model file has to agree with.
	codebookSize  = 1024
	embeddingSize = 192
	frameSamples  = 3840 // 80 ms
	maxRefFrames  = 125  // 10 s
	// padCode starts the last frame of a clip that older versions of VieNeu-TTS cut off
	// in the middle of a frame. It is an audible noise, which the model imitates.
	padCode = 455
	// maxEmbedding is far above the values of SpeakerEmb in real voices, which are less
	// than 5. The model squares them, and huge ones would overflow and give noise.
	maxEmbedding = 1e6
)

// reVoiceName keeps the name of a voice from leading out of the directory of voices.
var reVoiceName = regexp.MustCompile(`^[a-zA-Z0-9_-]{1,64}$`)

func validName(name string) bool {
	return reVoiceName.MatchString(name) && filepath.IsLocal(name) // not CON or the like on Windows
}

// check reports what makes a voice unusable.
func (v *Voice) check() error {
	if v == nil {
		return errors.New("the voice is nil")
	}
	if n := len(v.RefCodes); n < 1 || n > maxRefFrames {
		return fmt.Errorf("the voice has %d frames of codes, want 1 to %d", n, maxRefFrames)
	}
	for i, frame := range v.RefCodes {
		for _, c := range frame {
			if c < 0 || c >= codebookSize {
				return fmt.Errorf("frame %d of the voice has the code %d, want 0 to %d", i, c, codebookSize-1)
			}
		}
	}
	if n := len(v.SpeakerEmb); n != embeddingSize {
		return fmt.Errorf("the voice has %d values in SpeakerEmb, want %d", n, embeddingSize)
	}
	zero := true
	for i, x := range v.SpeakerEmb {
		if !(math.Abs(float64(x)) <= maxEmbedding) { // also if it is NaN
			return fmt.Errorf("the voice has the value %v in SpeakerEmb at index %d, want %v at most", x, i, maxEmbedding)
		}
		zero = zero && x == 0
	}
	if zero {
		return errors.New("the voice has only zeros in SpeakerEmb")
	}
	return nil
}

// prompt returns the frames of the voice without a noise at the end.
func (v *Voice) prompt() [][16]int32 {
	if last := len(v.RefCodes) - 1; last > 0 && v.RefCodes[last][0] == padCode {
		return v.RefCodes[:last]
	}
	return v.RefCodes
}

// voiceStore is the voices on the disk, each in a directory with its name. Nothing is
// cached, as it takes about a millisecond to read one.
type voiceStore struct {
	presets, custom string       // directories; custom is made when it is needed
	mu              sync.RWMutex // held while files are read or changed
}

// load reads a voice by its name, which has to match to the letter.
func (s *voiceStore) load(name string) (*Voice, error) {
	if !validName(name) {
		return nil, unknownVoice(name)
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	for _, dir := range []string{s.presets, s.custom} {
		stored, err := find(dir, name)
		if err != nil {
			return nil, err
		}
		if stored == name {
			return readVoice(dir, name, dir == s.custom)
		}
	}
	return nil, unknownVoice(name)
}

func unknownVoice(name string) error { return fmt.Errorf("%w %q", ErrUnknownVoice, name) }

// find returns how the directory dir spells name, which can differ in case, or "" if it
// has no such voice. Some file systems ignore the case and others do not, and this way
// the engine does the same on all of them.
func find(dir, name string) (string, error) {
	names, err := voiceNames(dir)
	if err != nil {
		return "", err
	}
	if slices.Contains(names, name) {
		return name, nil
	}
	i := slices.IndexFunc(names, func(n string) bool { return strings.EqualFold(n, name) })
	if i < 0 {
		return "", nil
	}
	return names[i], nil
}

// voiceNames returns what could be a voice in dir, in alphabetical order.
func voiceNames(dir string) ([]string, error) {
	entries, err := os.ReadDir(dir)
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return nil, fmt.Errorf("vieneu: voices: %w", err)
	}
	var names []string
	for _, e := range entries {
		if validName(e.Name()) {
			names = append(names, e.Name())
		}
	}
	return names, nil
}

// list returns the voices that can be read, the preset ones first.
func (s *voiceStore) list() ([]VoiceInfo, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	var infos []VoiceInfo
	for _, dir := range []string{s.presets, s.custom} {
		names, err := voiceNames(dir)
		if err != nil {
			return nil, err
		}
		for _, name := range names {
			if _, err := readVoice(dir, name, false); err == nil {
				infos = append(infos, VoiceInfo{name, dir == s.custom})
			}
		}
	}
	return infos, nil
}

func (s *voiceStore) save(name string, v *Voice) error {
	if !validName(name) {
		return invalidInput{fmt.Errorf("vieneu: %q cannot be the name of a voice: it takes 1 to 64 letters from a to z, digits, _ and -", name)}
	}
	if err := v.check(); err != nil {
		return invalidInput{fmt.Errorf("vieneu: %w", err)}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	preset, err1 := find(s.presets, name)
	stored, err2 := find(s.custom, name)
	if err := errors.Join(err1, err2); err != nil {
		return err
	}
	switch {
	case preset != "":
		return invalidInput{fmt.Errorf("vieneu: %q is the name of a preset voice", preset)}
	case stored != "" && stored != name:
		return invalidInput{fmt.Errorf("vieneu: there is a voice %q already, and names must differ in more than upper and lower case", stored)}
	}
	if err := s.replace(name, v); err != nil {
		return fmt.Errorf("vieneu: save the voice %q: %w", name, err)
	}
	return nil
}

// replace writes a voice beside the others and then moves it into its place, so that
// there is never one with files of two voices.
func (s *voiceStore) replace(name string, v *Voice) (err error) {
	if err := os.MkdirAll(s.custom, 0o755); err != nil {
		return err
	}
	// The dot keeps what a killed program leaves behind from being a voice.
	temp, err := os.MkdirTemp(s.custom, ".tmp-")
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, os.RemoveAll(temp)) }()
	fresh, old, target := filepath.Join(temp, "new"), filepath.Join(temp, "old"), filepath.Join(s.custom, name)
	if err := writeVoice(fresh, v); err != nil {
		return err
	}
	// A directory cannot replace another one in a single step.
	moved := os.Rename(target, old)
	if moved != nil && !errors.Is(moved, fs.ErrNotExist) {
		return moved
	}
	if err := os.Rename(fresh, target); err != nil {
		if moved == nil {
			err = errors.Join(err, os.Rename(old, target))
		}
		return err
	}
	return nil
}

func (s *voiceStore) delete(name string) error {
	if !validName(name) { // it becomes part of a path that is removed
		return unknownVoice(name)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	stored, err := find(s.custom, name)
	if err != nil {
		return err
	}
	if stored == name {
		if err := os.RemoveAll(filepath.Join(s.custom, name)); err != nil {
			return fmt.Errorf("vieneu: delete the voice %q: %w", name, err)
		}
		return nil
	}
	if preset, err := find(s.presets, name); err != nil || preset == name {
		return cmp.Or[error](err, invalidInput{fmt.Errorf("vieneu: %q is a preset voice, which cannot be deleted", name)})
	}
	return unknownVoice(name)
}

func readVoice(dir, name string, custom bool) (*Voice, error) {
	v := &Voice{Name: name, Custom: custom}
	err := eachLine(filepath.Join(dir, name, refCodesFile), func(fields []string) error {
		if len(fields) != 16 || len(v.RefCodes) == maxRefFrames {
			return fmt.Errorf("want at most %d lines of 16 codes", maxRefFrames)
		}
		var frame [16]int32
		for i, s := range fields {
			n, err := strconv.ParseInt(s, 10, 32)
			if err != nil {
				return err
			}
			frame[i] = int32(n)
		}
		v.RefCodes = append(v.RefCodes, frame)
		return nil
	})
	if err != nil {
		return nil, fmt.Errorf("vieneu: voice %q: %w", name, err)
	}
	err = eachLine(filepath.Join(dir, name, speakerEmbFile), func(fields []string) error {
		for _, s := range fields {
			x, err := strconv.ParseFloat(s, 32)
			if err != nil {
				return err
			}
			v.SpeakerEmb = append(v.SpeakerEmb, float32(x))
		}
		return nil
	})
	if err == nil {
		err = v.check()
	}
	if err != nil {
		return nil, fmt.Errorf("vieneu: voice %q: %w", name, err)
	}
	return v, nil
}

// eachLine calls f with the numbers of each line that has any. They are separated by
// spaces or commas.
func eachLine(path string, f func(fields []string) error) error {
	file, err := os.Open(path)
	if err != nil {
		return err
	}
	defer file.Close()
	data, err := io.ReadAll(io.LimitReader(file, maxVoiceFile+1))
	if err != nil {
		return err
	}
	if len(data) > maxVoiceFile {
		return fmt.Errorf("%s is larger than %d KB", path, maxVoiceFile>>10)
	}
	n := 0
	for line := range strings.Lines(string(data)) {
		n++
		fields := strings.FieldsFunc(line, func(r rune) bool { return isSpace(r) || r == ',' })
		if len(fields) == 0 {
			continue
		}
		if err := f(fields); err != nil {
			return fmt.Errorf("%s:%d: %w", path, n, err)
		}
	}
	return nil
}

func writeVoice(dir string, v *Voice) error {
	var codes, emb []byte
	for _, frame := range v.RefCodes {
		for i, c := range frame {
			if i > 0 {
				codes = append(codes, ' ')
			}
			codes = strconv.AppendInt(codes, int64(c), 10)
		}
		codes = append(codes, '\n')
	}
	for _, x := range v.SpeakerEmb {
		emb = append(strconv.AppendFloat(emb, float64(x), 'g', -1, 32), '\n')
	}
	if err := os.Mkdir(dir, 0o755); err != nil {
		return err
	}
	return errors.Join(
		os.WriteFile(filepath.Join(dir, refCodesFile), codes, 0o644),
		os.WriteFile(filepath.Join(dir, speakerEmbFile), emb, 0o644))
}
