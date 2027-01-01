package assets

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

const lockHelperEnv = "VIENEU_TEST_HOLD_LOCK"

// TestMain doubles as the "other process" of TestLockLeftByCrashedProcess.
func TestMain(m *testing.M) {
	if path := os.Getenv(lockHelperEnv); path != "" {
		unlock, err := acquireLock(context.Background(), path)
		if err != nil {
			fmt.Println(err)
			os.Exit(1)
		}
		fmt.Println("locked")
		time.Sleep(time.Minute) // the test kills this process long before
		unlock()
		os.Exit(0)
	}
	os.Exit(m.Run())
}

func hexSum(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

func specFor(url string, content []byte) AssetSpec {
	return AssetSpec{
		ID:      "thing",
		RelPath: "sub/thing.bin",
		URL:     url,
		SHA256:  hexSum(content),
		Size:    int64(len(content)),
	}
}

// serve answers every request with body and counts the requests.
func serve(t *testing.T, body []byte) (*httptest.Server, *atomic.Int64) {
	t.Helper()
	var hits atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.Write(body)
	}))
	t.Cleanup(srv.Close)
	return srv, &hits
}

func writeFile(t *testing.T, path string, content []byte) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, content, 0o644); err != nil {
		t.Fatal(err)
	}
}

func wantContent(t *testing.T, path string, want []byte) {
	t.Helper()
	got, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, want) {
		t.Fatalf("%s: got %q, want %q", path, got, want)
	}
}

// wantDirEntries checks the exact file names in dir, so leftovers show up.
func wantDirEntries(t *testing.T, dir string, want ...string) {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, e := range entries {
		got = append(got, e.Name())
	}
	if strings.Join(got, " ") != strings.Join(want, " ") {
		t.Fatalf("%s holds %q, want %q", dir, got, want)
	}
}

func wantMissing(t *testing.T, err error, path string) {
	t.Helper()
	var missing *ErrAssetMissing
	if !errors.As(err, &missing) {
		t.Fatalf("expected *ErrAssetMissing, got %v", err)
	}
	if missing.Path != path {
		t.Fatalf("missing path %q, want %q", missing.Path, path)
	}
}

func TestResolveOfflineReturnsErrAssetMissing(t *testing.T) {
	_, err := Resolve(context.Background(), ResolveOptions{Home: t.TempDir()})
	var missing *ErrAssetMissing
	if !errors.As(err, &missing) {
		t.Fatalf("expected *ErrAssetMissing, got %v", err)
	}
	if !errors.Is(err, &ErrAssetMissing{}) {
		t.Fatalf("errors.Is(%v, &ErrAssetMissing{}) = false", err)
	}
	if errors.Is(err, &ErrAssetMissing{Name: "some-other-asset"}) {
		t.Fatal("errors.Is matched a different asset")
	}
	msg := err.Error()
	if !strings.Contains(msg, "vieneu-v3-turbo-q8_0.gguf") || !strings.Contains(msg, "vieneu.Download") || !strings.Contains(msg, "`vieneu download`") {
		t.Fatalf("message must name the file, the function and the command: %q", msg)
	}
}

// TestAdviceForMissingFiles checks that the advice helps: only cached files come with a
// download, and that of the speaker encoder is an option.
func TestAdviceForMissingFiles(t *testing.T) {
	home := t.TempDir()
	gone := filepath.Join(home, "gone")
	core := func(opts ResolveOptions) error { _, err := Resolve(context.Background(), opts); return err }
	encoder := func(opts ResolveOptions) error {
		_, err := ResolveSpeakerEncoder(context.Background(), opts)
		return err
	}
	for name, c := range map[string]struct {
		err    error
		advice string
	}{
		"model":         {core(ResolveOptions{Home: home}), "; call vieneu.Download or run `vieneu download`"},
		"encoder":       {encoder(ResolveOptions{Home: home}), "; call vieneu.Download with IncludeSpeakerEncoder or run `vieneu download`"},
		"own model":     {core(ResolveOptions{Home: home, ModelPath: gone}), "; check the path"},
		"own dict":      {core(ResolveOptions{Home: home, DictPath: gone}), "; check the path"},
		"own voices":    {core(ResolveOptions{Home: home, VoicesDir: gone}), "; check the path"},
		"own encoder":   {core(ResolveOptions{Home: home, SpeakerEncoderPath: gone}), "; check the path"},
		"own encoder 2": {encoder(ResolveOptions{Home: home, SpeakerEncoderPath: gone}), "; check the path"},
	} {
		if !errors.Is(c.err, &ErrAssetMissing{}) || !strings.HasSuffix(c.err.Error(), c.advice) {
			t.Errorf("%s: got %v, want ErrAssetMissing with %q", name, c.err, c.advice)
		}
	}
	writeFile(t, speakerEncoderSpec.pathIn(home), []byte("short"))
	if err := encoder(ResolveOptions{Home: home}); err == nil || !strings.Contains(err.Error(), "IncludeSpeakerEncoder") {
		t.Errorf("a damaged encoder: %v", err)
	}
}

func TestDownloadVerifiesSHA256AndRejectsCorruption(t *testing.T) {
	good, bad := []byte("valid bytes"), []byte("wrong bytes")
	mux := http.NewServeMux()
	mux.HandleFunc("/good", func(w http.ResponseWriter, r *http.Request) { w.Write(good) })
	mux.HandleFunc("/bad", func(w http.ResponseWriter, r *http.Request) { w.Write(bad) })
	mux.HandleFunc("/short", func(w http.ResponseWriter, r *http.Request) { w.Write(good[:4]) })
	mux.HandleFunc("/long", func(w http.ResponseWriter, r *http.Request) { w.Write(append(good, "tail"...)) })
	mux.HandleFunc("/cut", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Length", fmt.Sprint(len(good)))
		w.Write(good[:4])
	})
	mux.HandleFunc("/error", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		w.Write(good) // right bytes, wrong status: still a failure
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()
	ctx := context.Background()

	t.Run("good", func(t *testing.T) {
		home := t.TempDir()
		if err := fetchAsset(ctx, home, specFor(srv.URL+"/good", good), nil); err != nil {
			t.Fatal(err)
		}
		wantContent(t, filepath.Join(home, "sub", "thing.bin"), good)
		wantDirEntries(t, filepath.Join(home, "sub"), "thing.bin")
	})

	for path, want := range map[string]string{
		"/bad":   "SHA-256 mismatch",
		"/short": "size",
		"/long":  "size",
		"/cut":   io.ErrUnexpectedEOF.Error(),
		"/error": "500",
	} {
		spec := specFor(srv.URL+path, good)

		t.Run(path[1:]+" leaves nothing", func(t *testing.T) {
			home := t.TempDir()
			err := fetchAsset(ctx, home, spec, nil)
			if err == nil || !strings.Contains(err.Error(), want) {
				t.Fatalf("got error %v, want one with %q", err, want)
			}
			if !strings.Contains(err.Error(), spec.ID) {
				t.Fatalf("error does not name the asset: %v", err)
			}
			wantDirEntries(t, filepath.Join(home, "sub"))
		})

		// A file that fails the pinned hash is why a download runs at all, but
		// only a verified download may take its place.
		t.Run(path[1:]+" keeps the existing file", func(t *testing.T) {
			home := t.TempDir()
			target := filepath.Join(home, "sub", "thing.bin")
			writeFile(t, target, []byte("older release"))
			if err := fetchAsset(ctx, home, spec, nil); err == nil {
				t.Fatal("expected an error")
			}
			wantContent(t, target, []byte("older release"))
			wantDirEntries(t, filepath.Join(home, "sub"), "thing.bin")
		})
	}
}

func TestFetchSkipsValidFile(t *testing.T) {
	content := []byte("valid bytes")
	srv, hits := serve(t, content)
	home := t.TempDir()
	writeFile(t, filepath.Join(home, "sub", "thing.bin"), content)
	if err := fetchAsset(context.Background(), home, specFor(srv.URL, content), nil); err != nil {
		t.Fatal(err)
	}
	if n := hits.Load(); n != 0 {
		t.Fatalf("a valid file was requested %d times", n)
	}
	// No lock file either: a complete cache may sit on a read-only disk.
	wantDirEntries(t, home, "sub")
}

func TestFetchReplacesCorruptFile(t *testing.T) {
	content := []byte("valid bytes")
	srv, _ := serve(t, content)
	home := t.TempDir()
	target := filepath.Join(home, "sub", "thing.bin")
	writeFile(t, target, []byte("wrong bytes"))
	if err := fetchAsset(context.Background(), home, specFor(srv.URL, content), nil); err != nil {
		t.Fatal(err)
	}
	wantContent(t, target, content)
}

func TestFetchRemovesTempFilesOfCrashedProcess(t *testing.T) {
	content := []byte("valid bytes")
	srv, _ := serve(t, content)
	home := t.TempDir()
	target := filepath.Join(home, "sub", "thing.bin")
	writeFile(t, target+".tmp.999999", []byte("vali"))
	if err := fetchAsset(context.Background(), home, specFor(srv.URL, content), nil); err != nil {
		t.Fatal(err)
	}
	wantDirEntries(t, filepath.Join(home, "sub"), "thing.bin")
}

func TestFetchReportsProgress(t *testing.T) {
	content := bytes.Repeat([]byte("x"), 200_000)
	srv, _ := serve(t, content)
	spec := specFor(srv.URL, content)
	last := int64(-1) // it starts with 0
	err := fetchAsset(context.Background(), t.TempDir(), spec, func(name string, done, total int64) {
		if name != spec.ID || total != spec.Size || done <= last || last < 0 && done != 0 {
			t.Errorf("progress(%q, %d, %d) after %d", name, done, total, last)
		}
		last = done
	})
	if err != nil {
		t.Fatal(err)
	}
	if last != spec.Size {
		t.Fatalf("last progress %d, want %d", last, spec.Size)
	}
}

func TestFetchCancelledMidBody(t *testing.T) {
	content := []byte("valid bytes")
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Length", fmt.Sprint(len(content)))
		w.Write(content[:4])
		w.(http.Flusher).Flush()
		<-r.Context().Done()
	}))
	defer srv.Close()
	home := t.TempDir()
	err := fetchAsset(ctx, home, specFor(srv.URL, content), func(string, int64, int64) { cancel() })
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("got %v, want context.Canceled", err)
	}
	wantDirEntries(t, filepath.Join(home, "sub"))
}

func TestFetchStalls(t *testing.T) {
	old := stallLimit
	defer func() { stallLimit = old }()
	stallLimit = 300 * time.Millisecond
	content := []byte("valid bytes")
	// A server that sends a byte from time to time may take longer than the limit.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/silent" {
			<-r.Context().Done()
			return
		}
		w.Header().Set("Content-Length", fmt.Sprint(len(content)))
		for i := range content {
			if r.URL.Path == "/stalls" && i == 4 {
				<-r.Context().Done()
				return
			}
			w.Write(content[i:][:1])
			w.(http.Flusher).Flush()
			time.Sleep(50 * time.Millisecond)
		}
	}))
	defer srv.Close()
	for _, path := range []string{"/silent", "/stalls"} {
		ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
		home := t.TempDir()
		err := fetchAsset(ctx, home, specFor(srv.URL+path, content), nil)
		cancel()
		if err == nil || !strings.Contains(err.Error(), "sent nothing for 300ms") || !strings.Contains(err.Error(), "thing") {
			t.Errorf("%s: error %v", path, err)
		}
		wantDirEntries(t, filepath.Join(home, "sub"))
	}
	if err := fetchAsset(context.Background(), t.TempDir(), specFor(srv.URL+"/slow", content), nil); err != nil {
		t.Errorf("a slow server: %v", err)
	}
}

func TestConcurrentFetchDownloadsOnce(t *testing.T) {
	content := bytes.Repeat([]byte("valid bytes"), 10_000)
	srv, hits := serve(t, content)
	home := t.TempDir()
	spec := specFor(srv.URL, content)
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			if err := fetchAsset(context.Background(), home, spec, nil); err != nil {
				t.Error(err)
			}
		})
	}
	wg.Wait()
	if n := hits.Load(); n != 1 {
		t.Errorf("downloaded %d times, want 1", n)
	}
	wantContent(t, filepath.Join(home, "sub", "thing.bin"), content)
}

func TestLockLeftByCrashedProcess(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("the lock is per process on this platform")
	}
	content := []byte("valid bytes")
	srv, _ := serve(t, content)
	home := t.TempDir()
	spec := specFor(srv.URL, content)

	other := exec.Command(os.Args[0])
	other.Env = append(os.Environ(), lockHelperEnv+"="+filepath.Join(home, lockName))
	out, err := other.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := other.Start(); err != nil {
		t.Fatal(err)
	}
	defer other.Process.Kill()
	if line, _ := bufio.NewReader(out).ReadString('\n'); line != "locked\n" {
		t.Fatalf("helper said %q", line)
	}

	// While the other process lives, waiting for it ends with the context.
	ctx, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
	defer cancel()
	if err := fetchAsset(ctx, home, spec, nil); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("lock held elsewhere: got %v, want context.DeadlineExceeded", err)
	}

	other.Process.Kill()
	other.Wait()
	ctx, cancel = context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := fetchAsset(ctx, home, spec, nil); err != nil {
		t.Fatalf("lock left by a killed process: %v", err)
	}
}

// fakeSet is a small pinned set whose files all come from one test server.
func fakeSet(t *testing.T) (assetSet, *atomic.Int64) {
	t.Helper()
	srv, hits := serve(t, []byte("data"))
	mk := func(id, rel string) AssetSpec {
		s := specFor(srv.URL, []byte("data"))
		s.ID, s.RelPath = id, rel
		return s
	}
	return assetSet{
		model:          mk("model", "model.gguf"),
		dict:           mk("dict", "dict.bin"),
		voices:         []AssetSpec{mk("a/ref", "voices/a/ref_codes.txt"), mk("a/emb", "voices/a/speaker.emb.txt")},
		speakerEncoder: mk("encoder", "encoder.onnx"),
	}, hits
}

func TestResolveUsesCacheOffline(t *testing.T) {
	set, hits := fakeSet(t)
	home := t.TempDir()
	for _, s := range set.core() {
		writeFile(t, s.pathIn(home), []byte("DATA")) // right size, not hashed
	}
	got, err := resolve(context.Background(), ResolveOptions{Home: home}, set)
	if err != nil {
		t.Fatal(err)
	}
	want := Paths{
		Home:               home,
		ModelPath:          filepath.Join(home, "model.gguf"),
		DictPath:           filepath.Join(home, "dict.bin"),
		VoicesDir:          filepath.Join(home, "voices"),
		CustomVoicesDir:    filepath.Join(home, "custom-voices"),
		SpeakerEncoderPath: filepath.Join(home, "encoder.onnx"),
	}
	if got != want {
		t.Fatalf("got %+v\nwant %+v", got, want)
	}

	// One voice file short.
	os.Remove(set.voices[1].pathIn(home))
	_, err = resolve(context.Background(), ResolveOptions{Home: home}, set)
	wantMissing(t, err, set.voices[1].pathIn(home))
	if n := hits.Load(); n != 0 {
		t.Fatalf("offline Resolve made %d requests", n)
	}
}

func TestResolveAutoDownloadFetchesOnlyMissing(t *testing.T) {
	set, hits := fakeSet(t)
	home := t.TempDir()
	writeFile(t, set.model.pathIn(home), []byte("DATA")) // right size, not hashed
	var started []string
	progress := func(name string, done, total int64) {
		if done == 0 {
			started = append(started, name)
		}
	}
	if _, err := resolve(context.Background(), ResolveOptions{Home: home, AutoDownload: true, Progress: progress}, set); err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(started, " "); got != "dict a/ref a/emb" {
		t.Errorf("progress of %q", got)
	}
	if n := hits.Load(); n != 3 { // dict + two voice files, no speaker encoder
		t.Fatalf("made %d requests, want 3", n)
	}
	wantContent(t, set.model.pathIn(home), []byte("DATA"))
	wantContent(t, set.dict.pathIn(home), []byte("data"))
}

func TestCachedFileWithWrongSize(t *testing.T) {
	ctx := context.Background()
	set, hits := fakeSet(t)
	core := func(opts ResolveOptions) error {
		_, err := resolve(ctx, opts, set)
		return err
	}
	encoder := func(opts ResolveOptions) error {
		_, err := resolveSpeakerEncoder(ctx, opts, set.speakerEncoder)
		return err
	}
	for _, c := range []struct {
		spec    AssetSpec
		resolve func(ResolveOptions) error
	}{
		{set.model, core},
		{set.dict, core},
		{set.voices[1], core},
		{set.speakerEncoder, encoder},
	} {
		for name, content := range map[string]string{"empty": "", "short": "dat", "long": "data+"} {
			t.Run(c.spec.ID+" "+name, func(t *testing.T) {
				home := t.TempDir()
				for _, s := range append(set.core(), set.speakerEncoder) {
					writeFile(t, s.pathIn(home), []byte("data"))
				}
				path := c.spec.pathIn(home)
				writeFile(t, path, []byte(content))
				before := hits.Load()

				err := c.resolve(ResolveOptions{Home: home})
				if err == nil || errors.Is(err, &ErrAssetMissing{}) {
					t.Fatalf("offline: got %v, want a wrong size error", err)
				}
				for _, want := range []string{c.spec.ID, path, fmt.Sprintf("%d bytes", len(content)), "want 4", "`vieneu download`"} {
					if !strings.Contains(err.Error(), want) {
						t.Errorf("offline: error lacks %q: %v", want, err)
					}
				}
				wantContent(t, path, []byte(content))
				if n := hits.Load() - before; n != 0 {
					t.Fatalf("offline: made %d requests", n)
				}

				if err := c.resolve(ResolveOptions{Home: home, AutoDownload: true}); err != nil {
					t.Fatal(err)
				}
				wantContent(t, path, []byte("data"))
				if n := hits.Load() - before; n != 1 {
					t.Fatalf("AutoDownload: made %d requests, want 1", n)
				}
			})
		}
	}
}

func TestResolveOverrides(t *testing.T) {
	set, hits := fakeSet(t)
	home, other := t.TempDir(), t.TempDir()
	file := filepath.Join(other, "mine.bin")
	writeFile(t, file, nil)
	ctx := context.Background()

	all := ResolveOptions{Home: home, ModelPath: file, DictPath: file, VoicesDir: other, SpeakerEncoderPath: file}
	got, err := resolve(ctx, all, set)
	if err != nil {
		t.Fatal(err)
	}
	if got.ModelPath != file || got.DictPath != file || got.VoicesDir != other || got.SpeakerEncoderPath != file {
		t.Fatalf("overrides not used: %+v", got)
	}

	gone := filepath.Join(other, "gone")
	for name, override := range map[string]func(*ResolveOptions, string){
		"model":   func(o *ResolveOptions, p string) { o.ModelPath = p },
		"dict":    func(o *ResolveOptions, p string) { o.DictPath = p },
		"voices":  func(o *ResolveOptions, p string) { o.VoicesDir = p },
		"encoder": func(o *ResolveOptions, p string) { o.SpeakerEncoderPath = p },
	} {
		t.Run(name, func(t *testing.T) {
			opts := ResolveOptions{Home: home, AutoDownload: true}
			override(&opts, gone)
			_, err := resolve(ctx, opts, set)
			wantMissing(t, err, gone)
		})
	}
	if n := hits.Load(); n != 0 {
		t.Fatalf("a missing override caused %d downloads", n)
	}

	// The wrong kind of path is an error, but nothing is missing.
	_, err = resolve(ctx, ResolveOptions{Home: home, ModelPath: other}, set)
	if err == nil || errors.Is(err, &ErrAssetMissing{}) {
		t.Fatalf("directory given as model: %v", err)
	}
}

func TestResolveSpeakerEncoder(t *testing.T) {
	set, hits := fakeSet(t)
	home := t.TempDir()
	ctx := context.Background()
	path := set.speakerEncoder.pathIn(home)

	_, err := resolveSpeakerEncoder(ctx, ResolveOptions{Home: home}, set.speakerEncoder)
	wantMissing(t, err, path)
	gone := filepath.Join(home, "gone.onnx")
	_, err = resolveSpeakerEncoder(ctx, ResolveOptions{Home: home, SpeakerEncoderPath: gone, AutoDownload: true}, set.speakerEncoder)
	wantMissing(t, err, gone)
	if n := hits.Load(); n != 0 {
		t.Fatalf("made %d requests, want 0", n)
	}

	got, err := resolveSpeakerEncoder(ctx, ResolveOptions{Home: home, AutoDownload: true}, set.speakerEncoder)
	if err != nil || got != path {
		t.Fatalf("got %q, %v", got, err)
	}
	wantContent(t, path, []byte("data"))

	_, err = ResolveSpeakerEncoder(ctx, ResolveOptions{Home: t.TempDir()})
	if !errors.Is(err, &ErrAssetMissing{}) {
		t.Fatalf("empty cache: got %v", err)
	}
}

func TestModelVariant(t *testing.T) {
	ctx := context.Background()
	for variant, file := range map[string]string{
		"":     "vieneu-v3-turbo-q8_0.gguf",
		"q8_0": "vieneu-v3-turbo-q8_0.gguf",
		"bf16": "vieneu-v3-turbo-bf16.gguf",
	} {
		home := t.TempDir()
		_, err := Resolve(ctx, ResolveOptions{Home: home, ModelVariant: variant})
		wantMissing(t, err, filepath.Join(home, file))
	}
	if _, err := Resolve(ctx, ResolveOptions{Home: t.TempDir(), ModelVariant: "q4"}); err == nil || errors.Is(err, &ErrAssetMissing{}) {
		t.Errorf("Resolve accepted variant q4: %v", err)
	}
	if err := Download(ctx, DownloadOptions{Home: t.TempDir(), ModelVariant: "q4"}); err == nil || !strings.Contains(err.Error(), "q4") {
		t.Errorf("Download accepted variant q4: %v", err)
	}
}

func TestDownloadHonoursCancelledContext(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := Download(ctx, DownloadOptions{Home: t.TempDir()}); !errors.Is(err, context.Canceled) {
		t.Fatalf("got %v, want context.Canceled", err)
	}
}

func TestDefaultHome(t *testing.T) {
	user := t.TempDir()
	t.Setenv("HOME", user)
	t.Setenv("USERPROFILE", user)
	xdg := t.TempDir()
	for _, c := range []struct{ vieneu, xdg, want string }{
		{"/some/where", xdg, "/some/where"},
		{"", xdg, filepath.Join(xdg, "vieneu-tts-go")},
		{"", "", filepath.Join(user, ".cache", "vieneu-tts-go")},
		{"", "relative", filepath.Join(user, ".cache", "vieneu-tts-go")},
	} {
		t.Setenv("VIENEU_HOME", c.vieneu)
		t.Setenv("XDG_CACHE_HOME", c.xdg)
		if got := DefaultHome(); got != c.want {
			t.Errorf("VIENEU_HOME=%q XDG_CACHE_HOME=%q: got %q, want %q", c.vieneu, c.xdg, got, c.want)
		}
	}
}

func TestNoHomeIsAnError(t *testing.T) {
	for _, k := range []string{"VIENEU_HOME", "XDG_CACHE_HOME", "HOME", "USERPROFILE"} {
		t.Setenv(k, "")
	}
	_, err := Resolve(context.Background(), ResolveOptions{})
	if err == nil || !strings.Contains(err.Error(), "VIENEU_HOME") {
		t.Fatalf("got %v", err)
	}
}

func TestVerifySHA256(t *testing.T) {
	path := filepath.Join(t.TempDir(), "f")
	writeFile(t, path, []byte("abc"))
	const sum = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
	if err := VerifySHA256(path, sum); err != nil {
		t.Error(err)
	}
	if err := VerifySHA256(path, strings.ToUpper(sum)); err != nil {
		t.Error(err)
	}
	if err := VerifySHA256(path, hexSum(nil)); err == nil || !strings.Contains(err.Error(), "SHA-256 mismatch") {
		t.Errorf("got %v", err)
	}
	if err := VerifySHA256(path+"x", sum); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("got %v", err)
	}
}

func TestPresetVoiceIDsPinned(t *testing.T) {
	ids := PresetVoiceIDs()
	if len(ids) != 25 {
		t.Fatalf("want 25 preset voices, got %d", len(ids))
	}
	ids[0] = "changed"
	if PresetVoiceIDs()[0] == "changed" {
		t.Fatal("callers can change the pinned list")
	}
}

func TestManifestIsWellFormed(t *testing.T) {
	const hf = "https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo/resolve/b5daee790bf7f94da74232259b4d8388dd2b80a7/"
	var all []AssetSpec
	for _, variant := range []string{"q8_0", "bf16"} {
		set, err := pinnedSet(variant)
		if err != nil {
			t.Fatal(err)
		}
		if len(set.voices) != 50 {
			t.Fatalf("%d voice files, want 50", len(set.voices))
		}
		all = append(all, set.model)
		if variant == "bf16" {
			all = append(append(all, set.dict, set.speakerEncoder), set.voices...)
		}
	}
	ids, paths, sums := map[string]bool{}, map[string]bool{}, map[string]bool{}
	for _, s := range all {
		if raw, err := hex.DecodeString(s.SHA256); err != nil || len(raw) != sha256.Size {
			t.Errorf("%s: bad SHA-256 %q", s.ID, s.SHA256)
		}
		if s.Size <= 0 || !filepath.IsLocal(filepath.FromSlash(s.RelPath)) {
			t.Errorf("bad size or path: %+v", s)
		}
		if ids[s.ID] || paths[s.RelPath] || sums[s.SHA256] {
			t.Errorf("duplicate entry: %+v", s)
		}
		ids[s.ID], paths[s.RelPath], sums[s.SHA256] = true, true, true
		if s.ID != "sea_g2p.bin" && !strings.HasPrefix(s.URL, hf) {
			t.Errorf("%s: URL is not pinned to the commit: %s", s.ID, s.URL)
		}
	}

	// The values that the plan spells out.
	set, _ := pinnedSet("")
	if set.model.SHA256 != "a60569e5d7dd6f24cbb7bb2e7c472bb988ad19563a4e78f0cc67cc53fd189bb4" ||
		set.model.URL != hf+"gguf/vieneu-v3-turbo-q8_0.gguf" {
		t.Errorf("model: %+v", set.model)
	}
	if set.dict.SHA256 != "4346e690d0711ebc5231e7a42c5c88aaf6e40377e894b4617c018fd81c6f4096" ||
		set.dict.URL != "https://github.com/pnnbao97/sea-g2p/releases/download/v0.13.1/sea_g2p.bin" {
		t.Errorf("dict: %+v", set.dict)
	}
	if set.speakerEncoder.Size != 28303423 || set.speakerEncoder.URL != hf+"speaker_encoder.onnx" {
		t.Errorf("speaker encoder: %+v", set.speakerEncoder)
	}
	if set.voices[0].URL != hf+"gguf/voices/adam/ref_codes.txt" {
		t.Errorf("first voice file: %+v", set.voices[0])
	}
}
