package assets

import (
	"context"
	"crypto/sha256"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// lockName is the one lock file of a cache home. It stays there after use:
// removing it could give two processes a lock on two different files.
const lockName = "download.lock"

// stallLimit is how long a server may send nothing. A slow download may take longer.
var stallLimit = 60 * time.Second // a variable for the tests

// DownloadOptions selects what Download fetches. Progress, if set, is called for
// each file when its download starts, with 0, and for each part of it that is written.
type DownloadOptions struct {
	Home, ModelVariant    string
	IncludeSpeakerEncoder bool
	Progress              func(name string, done, total int64)
}

// Download brings the pinned files into the cache. It hashes the files that are
// already there and fetches only the missing and the corrupt ones.
func Download(ctx context.Context, opts DownloadOptions) error {
	set, err := pinnedSet(opts.ModelVariant)
	if err != nil {
		return err
	}
	home, err := homeOrDefault(opts.Home)
	if err != nil {
		return err
	}
	specs := set.core()
	if opts.IncludeSpeakerEncoder {
		specs = append(specs, set.speakerEncoder)
	}
	for _, spec := range specs {
		if err := fetchAsset(ctx, home, spec, opts.Progress); err != nil {
			return err
		}
	}
	return nil
}

// fetchAsset makes sure that the verified file of spec is in the cache. The
// target path only ever changes by the rename of a verified file.
func fetchAsset(ctx context.Context, home string, spec AssetSpec, progress func(string, int64, int64)) error {
	target := spec.pathIn(home)
	// Before the lock, so that a complete cache also works on a read-only disk.
	if VerifySHA256(target, spec.SHA256) == nil {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
		return fmt.Errorf("vieneu: download %s: %w", spec.ID, err)
	}
	unlock, err := acquireLock(ctx, filepath.Join(home, lockName))
	if err != nil {
		return fmt.Errorf("vieneu: download %s: wait for lock: %w", spec.ID, err)
	}
	defer unlock()
	// The previous lock holder may have fetched this very file.
	if VerifySHA256(target, spec.SHA256) == nil {
		return nil
	}
	removeStaleTemps(target)
	if err := transfer(ctx, spec, target, progress); err != nil {
		return fmt.Errorf("vieneu: download %s: %w", spec.ID, err)
	}
	return nil
}

// removeStaleTemps deletes what a killed download left behind. Only the lock
// holder may call it.
func removeStaleTemps(target string) {
	dir, prefix := filepath.Dir(target), filepath.Base(target)+".tmp."
	entries, _ := os.ReadDir(dir)
	for _, e := range entries {
		if strings.HasPrefix(e.Name(), prefix) {
			os.Remove(filepath.Join(dir, e.Name()))
		}
	}
}

func transfer(ctx context.Context, spec AssetSpec, target string, progress func(string, int64, int64)) (err error) {
	if progress != nil {
		progress(spec.ID, 0, spec.Size)
	}
	stalled := fmt.Errorf("GET %s: the server has sent nothing for %v", spec.URL, stallLimit)
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	timer := time.AfterFunc(stallLimit, func() { cancel(stalled) })
	defer timer.Stop()
	defer func() {
		if err != nil && context.Cause(ctx) == stalled {
			err = stalled
		}
	}()

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, spec.URL, nil)
	if err != nil {
		return err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("GET %s: %s", spec.URL, resp.Status)
	}

	tmp := fmt.Sprintf("%s.tmp.%d", target, os.Getpid())
	f, err := os.OpenFile(tmp, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o644)
	if err != nil {
		return err
	}
	defer func() {
		if err != nil {
			f.Close()
			os.Remove(tmp)
		}
	}()

	h := sha256.New()
	w := io.MultiWriter(f, h)
	if progress != nil {
		w = &progressWriter{w: w, report: func(done int64) { progress(spec.ID, done, spec.Size) }}
	}
	// One byte over the limit is enough to see that the body is too long.
	n, err := io.Copy(w, io.LimitReader(&timedReader{resp.Body, timer}, spec.Size+1))
	if err != nil {
		return err
	}
	if n != spec.Size {
		return fmt.Errorf("GET %s: wrong size: read %d bytes, want %d", spec.URL, n, spec.Size)
	}
	if err := checkSum(spec.URL, h.Sum(nil), spec.SHA256); err != nil {
		return err
	}
	// Resolve trusts any file of the right size at target, so its bytes must be
	// on disk before the name is.
	if err := f.Sync(); err != nil {
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(tmp, target)
}

// timedReader starts the timer again for each read, and stops it in between, as what
// is done with the data is not the fault of the server.
type timedReader struct {
	r     io.Reader
	timer *time.Timer
}

func (t *timedReader) Read(b []byte) (int, error) {
	t.timer.Reset(stallLimit)
	defer t.timer.Stop()
	return t.r.Read(b)
}

type progressWriter struct {
	w      io.Writer
	done   int64
	report func(done int64)
}

func (p *progressWriter) Write(b []byte) (int, error) {
	n, err := p.w.Write(b)
	p.done += int64(n)
	p.report(p.done)
	return n, err
}
