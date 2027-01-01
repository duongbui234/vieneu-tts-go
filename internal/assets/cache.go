package assets

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

// ErrAssetMissing reports a file or directory that is not on the local disk.
type ErrAssetMissing struct {
	Name, Path string
	Override   bool // whether the caller gave the path, which no download changes
}

func (e *ErrAssetMissing) Error() string {
	advice := "check the path"
	if !e.Override {
		advice = downloadAdvice(e.Name)
	}
	return fmt.Sprintf("vieneu: %s not found at %s; %s", e.Name, e.Path, advice)
}

// downloadAdvice says how to get a file that is missing or damaged.
func downloadAdvice(name string) string {
	option := ""
	if name == speakerEncoderSpec.ID {
		option = " with IncludeSpeakerEncoder"
	}
	return "call vieneu.Download" + option + " or run `vieneu download`"
}

// Is matches any *ErrAssetMissing whose set names and paths are equal, so
// errors.Is(err, &ErrAssetMissing{}) matches every missing asset.
func (e *ErrAssetMissing) Is(target error) bool {
	t, ok := target.(*ErrAssetMissing)
	return ok && (t.Name == "" || t.Name == e.Name) && (t.Path == "" || t.Path == e.Path)
}

// Paths is where the engine reads its files, all of them absolute. Resolve has
// checked that overrides exist and that cached files have their pinned size, except
// CustomVoicesDir, which is created on the first saved voice, and a default
// SpeakerEncoderPath, which ResolveSpeakerEncoder checks.
type Paths struct {
	Home, ModelPath, DictPath, VoicesDir, CustomVoicesDir, SpeakerEncoderPath string
}

// ResolveOptions selects the cache home and overrides single paths. An override
// must exist, with any size: it is never replaced by a download.
type ResolveOptions struct {
	Home, ModelVariant, ModelPath, DictPath, VoicesDir, SpeakerEncoderPath string

	AutoDownload bool
	Progress     func(name string, done, total int64) // of AutoDownload, as in DownloadOptions
}

// DefaultHome is $VIENEU_HOME, else vieneu-tts-go under the user's cache
// directory. It is empty when the environment names no home at all.
func DefaultHome() string {
	if dir := os.Getenv("VIENEU_HOME"); dir != "" {
		return dir
	}
	// The XDG spec says to ignore a relative value.
	if dir := os.Getenv("XDG_CACHE_HOME"); filepath.IsAbs(dir) {
		return filepath.Join(dir, "vieneu-tts-go")
	}
	if dir, err := os.UserHomeDir(); err == nil {
		return filepath.Join(dir, ".cache", "vieneu-tts-go")
	}
	return ""
}

func homeOrDefault(home string) (string, error) {
	if home = cmp.Or(home, DefaultHome()); home == "" {
		return "", errors.New("vieneu: no cache directory: set VIENEU_HOME")
	}
	return absolute(home)
}

// absolute makes a path mean the same after a change of the working directory.
func absolute(path string) (string, error) {
	path, err := filepath.Abs(path)
	if err != nil {
		return "", fmt.Errorf("vieneu: %w", err)
	}
	return path, nil
}

// Resolve finds the files that speech with a preset voice needs. It only looks
// at the local disk, and checks that cached files have their pinned size but not
// their hashes, unless AutoDownload is set: then it downloads the pinned files
// that are missing or have the wrong size.
func Resolve(ctx context.Context, opts ResolveOptions) (Paths, error) {
	set, err := pinnedSet(opts.ModelVariant)
	if err != nil {
		return Paths{}, err
	}
	return resolve(ctx, opts, set)
}

func resolve(ctx context.Context, opts ResolveOptions, set assetSet) (Paths, error) {
	home, err := homeOrDefault(opts.Home)
	if err != nil {
		return Paths{}, err
	}

	// All overrides first, so a typo shows before a long download.
	for _, o := range []struct {
		name string
		path *string
		dir  bool
	}{
		{set.model.ID, &opts.ModelPath, false},
		{set.dict.ID, &opts.DictPath, false},
		{voicesDirName, &opts.VoicesDir, true},
		{set.speakerEncoder.ID, &opts.SpeakerEncoderPath, false},
	} {
		if *o.path == "" {
			continue
		}
		if *o.path, err = absolute(*o.path); err != nil {
			return Paths{}, err
		}
		if _, err := checkOverride(o.name, *o.path, o.dir); err != nil {
			return Paths{}, err
		}
	}

	var needed []AssetSpec
	if opts.ModelPath == "" {
		needed = append(needed, set.model)
	}
	if opts.DictPath == "" {
		needed = append(needed, set.dict)
	}
	if opts.VoicesDir == "" {
		needed = append(needed, set.voices...)
	}
	for _, spec := range needed {
		if err := ensurePinned(ctx, home, spec, opts); err != nil {
			return Paths{}, err
		}
	}

	return Paths{
		Home:               home,
		ModelPath:          cmp.Or(opts.ModelPath, set.model.pathIn(home)),
		DictPath:           cmp.Or(opts.DictPath, set.dict.pathIn(home)),
		VoicesDir:          cmp.Or(opts.VoicesDir, filepath.Join(home, voicesDirName)),
		CustomVoicesDir:    filepath.Join(home, customVoicesDirName),
		SpeakerEncoderPath: cmp.Or(opts.SpeakerEncoderPath, set.speakerEncoder.pathIn(home)),
	}, nil
}

// ResolveSpeakerEncoder is Resolve for the one file that only voice cloning
// needs.
func ResolveSpeakerEncoder(ctx context.Context, opts ResolveOptions) (string, error) {
	return resolveSpeakerEncoder(ctx, opts, speakerEncoderSpec)
}

func resolveSpeakerEncoder(ctx context.Context, opts ResolveOptions, spec AssetSpec) (string, error) {
	if path := opts.SpeakerEncoderPath; path != "" {
		if _, err := checkOverride(spec.ID, path, false); err != nil {
			return "", err
		}
		return path, nil
	}
	home, err := homeOrDefault(opts.Home)
	if err != nil {
		return "", err
	}
	if err := ensurePinned(ctx, home, spec, opts); err != nil {
		return "", err
	}
	return spec.pathIn(home), nil
}

// ensurePinned checks the size too, which catches a cut-off file without the
// cost of a full hash on every start.
func ensurePinned(ctx context.Context, home string, spec AssetSpec, opts ResolveOptions) error {
	path := spec.pathIn(home)
	info, err := checkExists(spec.ID, path, false)
	wrongSize := err == nil && info.Size() != spec.Size
	switch {
	case opts.AutoDownload && (wrongSize || errors.Is(err, &ErrAssetMissing{})):
		return fetchAsset(ctx, home, spec, opts.Progress)
	case wrongSize:
		return fmt.Errorf("vieneu: %s at %s has the wrong size: got %d bytes, want %d; %s",
			spec.ID, path, info.Size(), spec.Size, downloadAdvice(spec.ID))
	}
	return err
}

// checkOverride checks a path that the caller gave.
func checkOverride(name, path string, wantDir bool) (fs.FileInfo, error) {
	info, err := checkExists(name, path, wantDir)
	var missing *ErrAssetMissing
	if errors.As(err, &missing) {
		missing.Override = true
	}
	return info, err
}

func checkExists(name, path string, wantDir bool) (fs.FileInfo, error) {
	info, err := os.Stat(path)
	switch {
	case errors.Is(err, fs.ErrNotExist):
		return nil, &ErrAssetMissing{Name: name, Path: path}
	case err != nil:
		return nil, fmt.Errorf("vieneu: %s: %w", name, err)
	case wantDir && !info.IsDir():
		return nil, fmt.Errorf("vieneu: %s: %s is not a directory", name, path)
	case !wantDir && info.IsDir():
		return nil, fmt.Errorf("vieneu: %s: %s is a directory, not a file", name, path)
	}
	return info, nil
}

// VerifySHA256 reads the whole file and compares its SHA-256 with expectedHex.
func VerifySHA256(path, expectedHex string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return err
	}
	return checkSum(path, h.Sum(nil), expectedHex)
}

func checkSum(what string, sum []byte, expectedHex string) error {
	if got := hex.EncodeToString(sum); !strings.EqualFold(got, expectedHex) {
		return fmt.Errorf("SHA-256 mismatch for %s: got %s, want %s", what, got, expectedHex)
	}
	return nil
}
