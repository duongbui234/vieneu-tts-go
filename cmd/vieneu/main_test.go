package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	vieneu "github.com/duongbui234/vieneu-tts-go"
)

// fakeEngine notes what it is asked for.
type fakeEngine struct {
	mockService
	opts    vieneu.Options
	openErr error
	got     vieneu.Request
	err     error // of speech
	opened  bool
	closed  bool
}

func (f *fakeEngine) Close() error { f.closed = true; return nil }

// program is a run with a fake engine.
type program struct {
	engine    fakeEngine
	stdin     io.Reader
	download  func(ctx context.Context, opts vieneu.DownloadOptions) error
	stdoutPtr io.Writer // instead of the returned string
	listen    func(network, address string) (net.Listener, error)
}

func (c *program) run(t *testing.T, args ...string) (code int, stdout, stderr string) {
	t.Helper()
	return c.runContext(t, t.Context(), args...)
}

func (c *program) runContext(t *testing.T, ctx context.Context, args ...string) (code int, stdout, stderr string) {
	t.Helper()
	e := &c.engine
	if e.synthesize == nil {
		e.synthesize = func(_ context.Context, req vieneu.Request) (*vieneu.Audio, error) {
			e.got = req
			return &vieneu.Audio{Samples: ramp(24_000), SampleRate: 48_000}, e.err
		}
	}
	if e.stream == nil {
		e.stream = func(_ context.Context, req vieneu.Request, onChunk func(vieneu.Chunk) error) error {
			e.got = req
			if e.err != nil {
				return e.err
			}
			return errors.Join(onChunk(vieneu.Chunk{Samples: ramp(500), SampleRate: 48_000}), onChunk(vieneu.Chunk{Samples: ramp(700), SampleRate: 48_000, Final: true}))
		}
	}
	var out, errOut bytes.Buffer
	a := &app{
		stdin: c.stdin, stdout: &out, stderr: &errOut, download: c.download, listen: net.Listen,
		open: func(_ context.Context, opts vieneu.Options) (engine, error) {
			e.opts, e.opened = opts, true
			return e, e.openErr
		},
	}
	if a.stdin == nil {
		a.stdin = strings.NewReader("")
	}
	if c.listen != nil {
		a.listen = c.listen
	}
	if c.stdoutPtr != nil {
		a.stdout = c.stdoutPtr
	}
	code = a.run(ctx, args)
	if e.opened && e.openErr == nil && !e.closed {
		t.Errorf("%v: the engine is not closed", args)
	}
	return code, out.String(), errOut.String()
}

func TestHelp(t *testing.T) {
	names := []string{"speak", "stream", "clone", "voices", "download", "serve"}
	for _, args := range [][]string{{"help"}, {"-h"}, {"--help"}} {
		code, out, errOut := new(program).run(t, args...)
		if code != 0 || errOut != "" {
			t.Errorf("%v: exit code %d, %q", args, code, errOut)
		}
		for _, name := range names {
			if !strings.Contains(out, "\n  "+name+" ") {
				t.Errorf("%v: nothing about %s", args, name)
			}
		}
	}
	if code, out, errOut := new(program).run(t); code != 2 || out != "" || !strings.Contains(errOut, "speak") {
		t.Errorf("no command: exit code %d, %q, %q", code, out, errOut)
	}
	for _, name := range names {
		for _, args := range [][]string{{name, "-h"}, {name, "x", "--help"}, {"help", name}} {
			code, out, errOut := new(program).run(t, args...)
			if code != 0 || errOut != "" || !strings.Contains(out, "vieneu "+name) || !strings.Contains(out, "--model-dir DIR") {
				t.Errorf("%v: exit code %d, %q, %q", args, code, out, errOut)
			}
		}
	}
	_, out, _ := new(program).run(t, "stream", "-h")
	for _, want := range []string{"| aplay ", "| ffplay "} {
		if !strings.Contains(out, want) {
			t.Errorf("no %q in the help of stream", want)
		}
	}
}

func TestWrongUsage(t *testing.T) {
	clip := filepath.Join(t.TempDir(), "clip.wav")
	if err := os.WriteFile(clip, []byte("RIFF"), 0o600); err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		args string
		want string
	}{
		{"sing", `unknown command "sing"`},
		{"help sing", `unknown command "sing"`},
		{"speak a --loud", "-loud"},
		{"speak a --speed fast", "-speed"},
		{"speak a --speed 3", "0.5 to 2"},
		{"speak a --speed 0", "0.5 to 2"},
		{"stream a --speed 0.4", "0.5 to 2"},
		{"speak a --seed -1", "-seed"},
		{"speak a --format mp3", `"mp3"`},
		{"speak a --out=", "--out"},
		{"speak a --voice x --ref-audio " + clip, "--ref-audio"},
		{"stream a --out x.wav", "-out"},
		{"clone --name me", "one WAV file"},
		{"clone --name me a.wav b.wav", "one WAV file"},
		{"clone " + clip, "--name"},
		{"clone --name ../evil " + clip, "1 to 64"},
		{"voices x", `"x"`},
		{"download x", `"x"`},
		{"serve x", `"x"`},
		{"serve --addr 8080", "8080"},
		{"serve --allow-host=", "without a port"},
		{"serve --allow-host my-pc:8080", "without a port"},
		{"serve --allow-host http://my-pc", "without a port"},
		{"serve --allow-host my-pc/", "without a port"},
		{"serve --allow-host *", "without a port"},
		{"serve --allow-host *.example.com", "without a port"},
		{"serve --allow-host .", "without a port"},
		{"serve --allow-host a,b", "without a port"},
		{"serve --allow-host máy-tôi", "without a port"},
	} {
		run := new(program)
		code, out, errOut := run.run(t, strings.Fields(c.args)...)
		if code != 2 || out != "" || !strings.Contains(errOut, c.want) || !strings.Contains(errOut, "help") && !strings.Contains(errOut, "-h") {
			t.Errorf("%s: exit code %d, %q, %q", c.args, code, out, errOut)
		}
		if run.engine.opened {
			t.Errorf("%s: loaded the model first", c.args)
		}
	}
}

func TestFlagsAfterTheText(t *testing.T) {
	out := filepath.Join(t.TempDir(), "a.wav")
	for _, c := range []struct {
		args []string
		want string
	}{
		{[]string{"Xin chào", "--out", out}, "Xin chào"},
		{[]string{"-out=" + out, "Xin", "chào"}, "Xin chào"},
		{[]string{"Xin", "--out", out, "chào", "--speed=1"}, "Xin chào"},
		{[]string{"--out", out, "--", "-5", "--speed", "độ"}, "-5 --speed độ"},
		{[]string{"--out", out, "Trời", "--", "-5 độ", "--"}, "Trời -5 độ --"},
	} {
		run := new(program)
		if code, _, errOut := run.run(t, append([]string{"speak"}, c.args...)...); code != 0 || run.engine.got.Text != c.want {
			t.Errorf("%q: exit code %d, text %q, %s", c.args, code, run.engine.got.Text, errOut)
		}
	}
}

func TestSpeechRequest(t *testing.T) {
	dir := t.TempDir()
	clip, text := filepath.Join(dir, "clip.wav"), filepath.Join(dir, "một chương.txt")
	if err := errors.Join(os.WriteFile(clip, []byte("RIFF"), 0o600), os.WriteFile(text, []byte("\ufeffChương một.\r\n"), 0o600)); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(dir, "a.wav")
	for name, c := range map[string]struct {
		args  []string
		stdin string
		want  vieneu.Request
	}{
		"defaults": {[]string{"Chào."}, "", vieneu.Request{Text: "Chào.", Speed: 1}},
		"voice":    {[]string{"Chào.", "--voice", "me", "--speed", "1.5", "--seed", "18446744073709551615"}, "", vieneu.Request{Text: "Chào.", Voice: "me", Speed: 1.5, Seed: 1<<64 - 1}},
		"clip":     {[]string{"Chào.", "--ref-audio", clip}, "", vieneu.Request{Text: "Chào.", Speed: 1, RefAudioWAV: []byte("RIFF")}},
		"file":     {[]string{text}, "", vieneu.Request{Text: "Chương một.\r\n", Speed: 1}},
		"stdin":    {nil, "Từ stdin.", vieneu.Request{Text: "Từ stdin.", Speed: 1}},
		"dash":     {[]string{"-"}, "Từ stdin.", vieneu.Request{Text: "Từ stdin.", Speed: 1}},
		"no file":  {[]string{"Mở", "a.txt"}, "", vieneu.Request{Text: "Mở a.txt", Speed: 1}},
		"sentence": {[]string{"Mở file a.txt"}, "", vieneu.Request{Text: "Mở file a.txt", Speed: 1}},
	} {
		for _, name2 := range []string{"speak", "stream"} {
			args := append([]string{name2, "--variant", "bf16", "--threads", "3", "--model-dir", "D", "--model", "M", "--dict", "I", "--voices-dir", "V", "--speaker-encoder", "E"}, c.args...)
			if name2 == "speak" {
				args = append(args, "--out", out)
			}
			run := &program{stdin: strings.NewReader(c.stdin)}
			code, _, errOut := run.run(t, args...)
			if code != 0 || !reflect.DeepEqual(run.engine.got, c.want) {
				t.Errorf("%s %s: exit code %d, %s, request %+v", name2, name, code, errOut, run.engine.got)
			}
			if want := (vieneu.Options{Home: "D", ModelVariant: "bf16", ModelPath: "M", DictPath: "I", VoicesDir: "V", SpeakerEncoderPath: "E", Threads: 3}); run.engine.opts != want {
				t.Errorf("%s %s: options %+v", name2, name, run.engine.opts)
			}
		}
	}
}

func TestTextErrors(t *testing.T) {
	dir := t.TempDir()
	utf16 := filepath.Join(dir, "utf16.txt")
	if err := os.WriteFile(utf16, []byte("\xff\xfeX\x00"), 0o600); err != nil {
		t.Fatal(err)
	}
	for name, c := range map[string]struct {
		args []string
		want string
	}{
		"empty stdin":    {nil, "empty"},
		"empty argument": {[]string{" "}, "empty"},
		"UTF-16":         {[]string{utf16}, "UTF-8"},
		"a missing file": {[]string{filepath.Join(dir, "none.txt")}, "none.txt"},
		"a missing clip": {[]string{"a", "--ref-audio", filepath.Join(dir, "none.wav")}, "none.wav"},
	} {
		run := new(program)
		if code, _, errOut := run.run(t, append([]string{"speak"}, c.args...)...); code != 1 || !strings.Contains(errOut, c.want) || run.engine.opened {
			t.Errorf("%s: exit code %d, %q, loaded the model: %v", name, code, errOut, run.engine.opened)
		}
	}
}

// terminal returns something like one, which is the other end of a terminal.
func terminal(t *testing.T) *os.File {
	t.Helper()
	f, err := os.OpenFile("/dev/ptmx", os.O_RDWR, 0)
	if err != nil {
		t.Skip(err)
	}
	t.Cleanup(func() { f.Close() })
	return f
}

func TestTerminals(t *testing.T) {
	tty := terminal(t)
	for _, c := range []struct {
		run  *program
		args string
		want string
	}{
		{&program{stdin: tty}, "speak", "no text"},
		{&program{stdin: tty}, "stream -", "no text"},
		{&program{stdoutPtr: tty}, "stream a", "aplay"},
		{&program{stdoutPtr: tty}, "speak a --out -", "terminal"},
	} {
		if code, _, errOut := c.run.run(t, strings.Fields(c.args)...); code != 2 || !strings.Contains(errOut, c.want) || c.run.engine.opened {
			t.Errorf("%s: exit code %d, %q", c.args, code, errOut)
		}
	}
	null, err := os.OpenFile(os.DevNull, os.O_WRONLY, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer null.Close()
	if runtime.GOOS != "windows" && isTerminal(null) {
		t.Error("the null device counts as a terminal")
	}
}

func TestSpeakWritesTheFile(t *testing.T) {
	t.Chdir(t.TempDir())
	code, out, errOut := new(program).run(t, "speak", "Chào.")
	data, err := os.ReadFile("vieneu.wav")
	if code != 0 || err != nil || len(data) != 48_044 || string(data[:4]) != "RIFF" || binary.LittleEndian.Uint32(data[24:]) != 48_000 {
		t.Errorf("exit code %d, error %v, %d bytes", code, err, len(data))
	}
	if out != "" || !strings.Contains(errOut, "vieneu.wav") || !strings.Contains(errOut, "0.5 s") {
		t.Errorf("stdout %q, stderr %q", out, errOut)
	}

	if code, _, errOut = new(program).run(t, "speak", "Chào.", "--format", "pcm", "--out", "vieneu.wav"); code != 0 {
		t.Error(errOut)
	}
	if data, _ = os.ReadFile("vieneu.wav"); !bytes.Equal(data, pcm(ramp(24_000))) {
		t.Errorf("%d bytes of PCM", len(data))
	}
	code, out, errOut = new(program).run(t, "speak", "Chào.", "--out=-", "--format=pcm")
	if code != 0 || out != string(pcm(ramp(24_000))) {
		t.Errorf("exit code %d, %d bytes on stdout, %s", code, len(out), errOut)
	}

	// The old file stays when something goes wrong, and nothing else is left.
	failed := program{engine: fakeEngine{err: errors.New("vieneu: broken model")}}
	if code, _, errOut := failed.run(t, "speak", "Chào.", "--out", "vieneu.wav"); code != 1 || errOut != "vieneu: broken model\n" {
		t.Errorf("exit code %d, %q", code, errOut)
	}
	if again, _ := os.ReadFile("vieneu.wav"); !bytes.Equal(again, data) {
		t.Error("the file changed")
	}
	if err := writeFile("vieneu.wav", func(w io.Writer) error {
		w.Write([]byte("half"))
		return errors.New("disk full")
	}); err == nil || !strings.Contains(err.Error(), "disk full") {
		t.Errorf("error %v", err)
	}
	if again, _ := os.ReadFile("vieneu.wav"); !bytes.Equal(again, data) {
		t.Error("the file changed")
	}
	if entries, _ := os.ReadDir("."); len(entries) != 1 {
		t.Errorf("files %v", entries)
	}

	// What cannot be written shows before the work, and devices are not replaced.
	for _, path := range []string{filepath.Join("none", "a.wav"), "."} {
		run := new(program)
		if code, _, errOut := run.run(t, "speak", "Chào.", "--out", path); code != 1 || run.engine.opened {
			t.Errorf("%s: exit code %d, %q", path, code, errOut)
		}
	}
	if code, _, errOut := new(program).run(t, "speak", "Chào.", "--out", os.DevNull); code != 0 {
		t.Error(errOut)
	}
	if info, err := os.Stat(os.DevNull); err != nil || info.Mode().IsRegular() {
		t.Errorf("the null device is %v, error %v", info, err)
	}
}

// TestSpeakWritesThroughLinks also has links like /dev/stdout, which lead to an open file.
func TestSpeakWritesThroughLinks(t *testing.T) {
	t.Chdir(t.TempDir())
	want := string(pcm(ramp(24_000)))
	speak := func(t *testing.T, target string) (code int, stderr string) {
		t.Helper()
		link := strings.ReplaceAll(t.Name(), "/", "_")
		if err := os.Symlink(target, link); err != nil {
			t.Skip(err)
		}
		code, _, stderr = new(program).run(t, "speak", "Chào.", "--format=pcm", "--out", link)
		if got, err := os.Readlink(link); err != nil || got != target {
			t.Errorf("the link leads to %q, error %v", got, err)
		}
		return code, stderr
	}
	holds := func(t *testing.T, path string) {
		t.Helper()
		if data, err := os.ReadFile(path); err != nil || string(data) != want {
			t.Errorf("%d bytes, error %v", len(data), err)
		}
	}
	if err := errors.Join(os.Mkdir("dir", 0o700), os.WriteFile("dir/old", []byte("old"), 0o600)); err != nil {
		t.Fatal(err)
	}
	t.Run("file", func(t *testing.T) {
		if code, stderr := speak(t, "dir/old"); code != 0 {
			t.Error(stderr)
		}
		holds(t, "dir/old")
	})
	t.Run("nothing", func(t *testing.T) {
		if code, stderr := speak(t, "dir/new"); code != 0 {
			t.Error(stderr)
		}
		holds(t, "dir/new")
	})
	if entries, _ := os.ReadDir("dir"); len(entries) != 2 {
		t.Errorf("files %v", entries)
	}

	if runtime.GOOS == "windows" {
		return
	}
	t.Run("open file", func(t *testing.T) {
		f, err := os.Create("open")
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		if code, stderr := speak(t, fmt.Sprintf("/dev/fd/%d", f.Fd())); code != 0 {
			t.Error(stderr)
		}
		holds(t, "open")
	})
	t.Run("pipe", func(t *testing.T) {
		r, w, err := os.Pipe()
		if err != nil {
			t.Fatal(err)
		}
		defer r.Close()
		got := make(chan string)
		go func() {
			data, _ := io.ReadAll(r)
			got <- string(data)
		}()
		code, stderr := speak(t, fmt.Sprintf("/dev/fd/%d", w.Fd()))
		w.Close()
		if data := <-got; code != 0 || data != want {
			t.Errorf("exit code %d, %d bytes, %s", code, len(data), stderr)
		}
	})
	t.Run("closed pipe", func(t *testing.T) {
		r, w, err := os.Pipe()
		if err != nil {
			t.Fatal(err)
		}
		defer w.Close()
		r.Close()
		if code, stderr := speak(t, fmt.Sprintf("/dev/fd/%d", w.Fd())); code != 1 || !strings.Contains(stderr, "broken pipe") {
			t.Errorf("exit code %d, %q", code, stderr)
		}
	})
}

func TestSpeakKeepsPermissions(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("Windows has other permissions")
	}
	t.Chdir(t.TempDir())
	// The second has more of them than a new file gets.
	for _, mode := range []os.FileMode{0o600, 0o666} {
		if err := errors.Join(os.WriteFile("a.wav", nil, mode), os.Chmod("a.wav", mode)); err != nil {
			t.Fatal(err)
		}
		if code, _, stderr := new(program).run(t, "speak", "Chào.", "--out", "a.wav"); code != 0 {
			t.Error(stderr)
		}
		if info, err := os.Stat("a.wav"); err != nil || info.Mode() != mode || info.Size() == 0 {
			t.Errorf("%v became %v, error %v", mode, info.Mode(), err)
		}
	}

	if os.Getuid() == 0 {
		t.Skip("root can write anything")
	}
	if err := os.Chmod("a.wav", 0o400); err != nil {
		t.Fatal(err)
	}
	run := new(program)
	if code, _, stderr := run.run(t, "speak", "Chào.", "--out", "a.wav"); code != 1 || run.engine.opened || !strings.Contains(stderr, "a.wav: permission denied") {
		t.Errorf("a file that is read-only: exit code %d, %q", code, stderr)
	}
	// A file can be open for writing where no other can be made.
	if err := errors.Join(os.Chmod("a.wav", 0o600), os.Truncate("a.wav", 0), os.Chmod(".", 0o500)); err != nil {
		t.Fatal(err)
	}
	defer os.Chmod(".", 0o700)
	if code, _, stderr := new(program).run(t, "speak", "Chào.", "--out", "a.wav"); code != 0 {
		t.Error(stderr)
	}
	if info, err := os.Stat("a.wav"); err != nil || info.Size() != 48_044 {
		t.Errorf("file %v, error %v", info, err)
	}
}

func TestStream(t *testing.T) {
	code, out, errOut := new(program).run(t, "stream", "Chào.")
	if want := string(pcm(ramp(500))) + string(pcm(ramp(700))); code != 0 || out != want || errOut != "" {
		t.Errorf("exit code %d, %d bytes, %q", code, len(out), errOut)
	}

	// The player has quit.
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	r.Close()
	closed := program{stdoutPtr: w}
	if code, _, errOut := closed.run(t, "stream", "Chào."); code != 0 || errOut != "" {
		t.Errorf("a closed pipe: exit code %d, %q", code, errOut)
	}
}

func TestFailures(t *testing.T) {
	missing := fmt.Errorf("%w; call vieneu.Download or run `vieneu download`", vieneu.ErrAssetMissing)
	wrongPath := fmt.Errorf("%w; check the path", vieneu.ErrAssetMissing)
	for name, c := range map[string]struct {
		openErr, err error
		args         string
		want         []string
	}{
		"no model":      {missing, nil, "voices", []string{"run `vieneu download`"}},
		"other home":    {missing, nil, "speak a --model-dir D", []string{"run `vieneu download`", "the same --model-dir and --variant"}},
		"wrong path":    {wrongPath, nil, "speak a --model-dir D --model x", []string{"; check the path\n"}},
		"unknown voice": {nil, fmt.Errorf("%w %q", vieneu.ErrUnknownVoice, "x"), "stream a --voice x", []string{`vieneu: unknown voice "x"`, "`vieneu voices`"}},
		"no clip":       {nil, nil, "clone --name me none.wav", []string{"none.wav"}},
		"port in use":   {nil, nil, "serve --addr 127.0.0.1:99999", []string{"99999"}},
	} {
		run := &program{engine: fakeEngine{openErr: c.openErr, err: c.err}}
		code, _, errOut := run.run(t, strings.Fields(c.args)...)
		if code != 1 || strings.Contains(errOut, "vieneu: vieneu:") {
			t.Errorf("%s: exit code %d, %q", name, code, errOut)
		}
		for _, want := range c.want {
			if !strings.Contains(errOut, want) {
				t.Errorf("%s: no %q in %q", name, want, errOut)
			}
		}
	}
}

func TestInterrupt(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	run := new(program)
	run.engine.synthesize = func(ctx context.Context, _ vieneu.Request) (*vieneu.Audio, error) {
		cancel()
		<-ctx.Done()
		return nil, ctx.Err()
	}
	if code, _, errOut := run.runContext(t, ctx, "speak", "a", "--out", filepath.Join(t.TempDir(), "a")); code != 1 || errOut != "vieneu: interrupted\n" {
		t.Errorf("exit code %d, %q", code, errOut)
	}

	// Also while it waits for the text.
	r, w := io.Pipe()
	defer w.Close()
	if code, _, errOut := (&program{stdin: r}).runContext(t, ctx, "speak"); code != 1 || errOut != "vieneu: interrupted\n" {
		t.Errorf("exit code %d, %q", code, errOut)
	}
}

func TestVoicesAndClone(t *testing.T) {
	clip := filepath.Join(t.TempDir(), "clip.wav")
	if err := os.WriteFile(clip, []byte("RIFF, or so"), 0o600); err != nil {
		t.Fatal(err)
	}
	voices := []vieneu.VoiceInfo{{Name: "doan_trang"}, {Name: "xuan_vinh"}, {Name: "me", Custom: true}}
	run := &program{engine: fakeEngine{mockService: mockService{voices: voices}}}
	if code, out, errOut := run.run(t, "voices"); code != 0 || out != "doan_trang\nxuan_vinh\nme\tcustom\n" || errOut != "" {
		t.Errorf("exit code %d, %q, %q", code, out, errOut)
	}
	for name, want := range map[string]string{"me": "replaced", "you": "saved"} {
		voice, saved := &vieneu.Voice{}, ""
		run := &program{engine: fakeEngine{mockService: mockService{voices: voices}}}
		run.engine.clone = func(_ context.Context, data []byte) (*vieneu.Voice, error) {
			if string(data) != "RIFF, or so" {
				t.Errorf("clip %q", data)
			}
			return voice, nil
		}
		run.engine.save = func(n string, v *vieneu.Voice) error {
			if v != voice {
				t.Error("saved another voice")
			}
			saved = n
			return nil
		}
		if code, _, errOut := run.run(t, "clone", "--name", name, clip); code != 0 || saved != name || !strings.Contains(errOut, want) {
			t.Errorf("%s: exit code %d, saved %q, %q", name, code, saved, errOut)
		}
	}
}

func TestDownload(t *testing.T) {
	var got vieneu.DownloadOptions
	run := &program{download: func(_ context.Context, opts vieneu.DownloadOptions) error {
		got = opts
		opts.Progress("model.gguf", 0, 200e6)
		opts.Progress("model.gguf", 100e6, 200e6) // too soon for another line
		return nil
	}}
	code, out, errOut := run.run(t, "download", "--variant", "bf16", "--model-dir", "D")
	if code != 0 || out != "" || errOut != "model.gguf: 0% of 200.0 MB\nvieneu: all files are in place\n" {
		t.Errorf("exit code %d, %q, %q", code, out, errOut)
	}
	if got.Home != "D" || got.ModelVariant != "bf16" || !got.IncludeSpeakerEncoder || run.engine.opened {
		t.Errorf("options %+v", got)
	}
	run.download = func(context.Context, vieneu.DownloadOptions) error {
		return errors.New("vieneu: download x: no network")
	}
	if code, _, errOut := run.run(t, "download"); code != 1 || errOut != "vieneu: download x: no network\n" {
		t.Errorf("exit code %d, %q", code, errOut)
	}

	// On a terminal there is one line, which is cleared at the end.
	var b strings.Builder
	p := &progress{w: &b, terminal: true}
	p.show("a long name", 1e6, 2e6)
	p.last = time.Time{}
	p.show("x", 2e6, 2e6)
	p.end()
	lines := strings.Split(b.String(), "\r")
	if len(lines) != 5 || strings.TrimSpace(lines[1]) != "a long name: 50% of 2.0 MB" || len(lines[2]) != len(lines[1]) || strings.TrimSpace(lines[3]) != "" || lines[4] != "" || strings.Contains(b.String(), "\n") {
		t.Errorf("%q", lines)
	}
}

// running starts the server of an engine and returns its address, what stops it, and
// what waits for its end.
func running(t *testing.T, e *mockService, grace time.Duration) (url string, stop func(), ended chan error) {
	t.Helper()
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	t.Cleanup(cancel)
	ended = make(chan error, 1)
	go func() { ended <- serve(ctx, l, e, grace) }()
	return "http://" + l.Addr().String(), cancel, ended
}

func TestShutdown(t *testing.T) {
	captureLog(t)
	started, release := make(chan struct{}), make(chan struct{})
	e := &mockService{synthesize: func(ctx context.Context, _ vieneu.Request) (*vieneu.Audio, error) {
		close(started)
		select {
		case <-release:
			return &vieneu.Audio{Samples: ramp(10), SampleRate: 48_000}, nil
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}}
	say := func(url string) (status int, err error) {
		resp, err := http.Post(url+"/v1/audio/speech", "application/json", strings.NewReader(`{"input":"a"}`))
		if err != nil {
			return 0, err
		}
		defer resp.Body.Close()
		_, err = io.Copy(io.Discard, resp.Body)
		return resp.StatusCode, err
	}

	// A running request gets its answer, and a new one does not.
	url, stop, ended := running(t, e, time.Minute)
	answered := make(chan error, 1)
	go func() {
		status, err := say(url)
		if status != 200 {
			err = fmt.Errorf("status %d, error %v", status, err)
		}
		answered <- err
	}()
	<-started
	stop()
	wait(t, "refusal", func() bool {
		conn, err := net.Dial("tcp", strings.TrimPrefix(url, "http://"))
		if err == nil {
			conn.Close()
		}
		return err != nil
	})
	select {
	case err := <-ended:
		t.Errorf("ended before the request: %v", err)
	default:
	}
	close(release)
	if err := <-answered; err != nil {
		t.Error(err)
	}
	if err := <-ended; err != nil {
		t.Error(err)
	}

	// But it does not wait forever.
	started, release = make(chan struct{}), make(chan struct{})
	url, stop, ended = running(t, e, 50*time.Millisecond)
	go func() {
		_, err := say(url)
		answered <- err
	}()
	<-started
	stop()
	if err := <-ended; err != nil {
		t.Error(err)
	}
	if err := <-answered; err == nil {
		t.Error("a cancelled request has an answer")
	}
	wait(t, "end of the call", func() bool { return e.running.Load() == 0 })
}

// failingListener has an error for the server when fail is closed.
type failingListener struct {
	net.Listener
	conns, fail chan struct{}
}

func (l *failingListener) Accept() (net.Conn, error) {
	select {
	case <-l.conns: // the only one
		return l.Listener.Accept()
	case <-l.fail:
		return nil, errors.New("broken network")
	}
}

func TestFailedListenerEndsTheRequests(t *testing.T) {
	captureLog(t)
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	failing := &failingListener{l, make(chan struct{}, 1), make(chan struct{})}
	failing.conns <- struct{}{}
	e := &mockService{synthesize: func(ctx context.Context, _ vieneu.Request) (*vieneu.Audio, error) {
		close(failing.fail)
		<-ctx.Done()
		return nil, ctx.Err()
	}}
	answered := make(chan error, 1)
	go func() {
		client := http.Client{Timeout: 5 * time.Second}
		_, err := client.Post("http://"+l.Addr().String()+"/v1/audio/speech", "application/json", strings.NewReader(`{"input":"a"}`))
		answered <- err
	}()
	if err := serve(t.Context(), failing, e, time.Minute); err == nil || err.Error() != "broken network" {
		t.Errorf("error %v", err)
	}
	if err := <-answered; err == nil || os.IsTimeout(err) {
		t.Errorf("the request goes on: %v", err)
	}
}

// TestPausedListener checks that little speech waits in the network, as a pause is over
// for the server only when much of that has been read.
func TestPausedListener(t *testing.T) {
	captureLog(t)
	var made atomic.Int64
	e := &mockService{stream: func(_ context.Context, _ vieneu.Request, onChunk func(vieneu.Chunk) error) error {
		c := vieneu.Chunk{Samples: ramp(maxPiece / 2), SampleRate: 48_000}
		for {
			if err := onChunk(c); err != nil {
				return err
			}
			made.Add(maxPiece)
		}
	}}
	url, _, _ := running(t, e, time.Minute)
	conn, err := net.Dial("tcp", strings.TrimPrefix(url, "http://"))
	if err != nil {
		t.Fatal(err)
	}
	conn.(*net.TCPConn).SetReadBuffer(64 << 10)
	body := `{"input":"a","response_format":"pcm"}`
	fmt.Fprintf(conn, "POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\nContent-Length: %d\r\n\r\n%s", len(body), body)
	before := int64(-1)
	wait(t, "pause", func() bool {
		now := made.Load()
		if now > 0 && now == before {
			return true
		}
		before = now
		time.Sleep(200 * time.Millisecond)
		return false
	})
	if waiting := before - streamPieces*maxPiece; waiting > 1<<20 {
		t.Errorf("%d bytes wait in the network", waiting)
	}
	conn.Close()
	wait(t, "end of the call", func() bool { return e.running.Load() == 0 })
}

func TestServeCommand(t *testing.T) {
	logged := captureLog(t)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	go func() {
		for !strings.Contains(logged.String(), "listening") && ctx.Err() == nil {
			time.Sleep(time.Millisecond)
		}
		cancel()
	}()
	code, _, errOut := new(program).runContext(t, ctx, "serve", "--addr", "localhost:0")
	if got := logged.String(); code != 0 || errOut != "" || !strings.Contains(got, "http://127.0.0.1:") || strings.Contains(got, "authentication") {
		t.Errorf("exit code %d, %q, log %q", code, errOut, got)
	}

	for ip, want := range map[string]bool{"127.0.0.1": false, "127.0.0.2": false, "::1": false, "0.0.0.0": true, "::": true, "192.168.1.2": true} {
		if got := reachable(&net.TCPAddr{IP: net.ParseIP(ip), Port: 8080}); got != want {
			t.Errorf("%s is reachable from other computers: %v", ip, got)
		}
	}
}

// TestHostNamesOfServe checks the names in --addr and --allow-host.
func TestHostNamesOfServe(t *testing.T) {
	captureLog(t)
	for _, c := range []struct {
		args    string
		allowed []string
		refused []string
	}{
		{"", []string{"localhost:8080"}, []string{"my-pc"}},
		{"--addr My-PC:8080", []string{"my-pc:8080", "MY-PC"}, []string{"evil.example", "tts"}},
		{"--addr :8080", []string{"192.168.1.2:8080"}, []string{"my-pc", ":8080", "."}},
		{"--addr my-pc:8080 --allow-host tts --allow-host Tts.Example.", []string{"my-pc", "tts:80", "tts.example"}, []string{"example", "evil.example"}},
	} {
		ctx, cancel := context.WithCancel(t.Context())
		addresses := make(chan string, 1)
		run := &program{listen: func(network, address string) (net.Listener, error) {
			if want := "my-pc:8080"; strings.Contains(c.args, "my-pc") && address != want {
				t.Errorf("%s: listens on %s", c.args, address)
			}
			l, err := net.Listen(network, "127.0.0.1:0") // as my-pc is no name of this computer
			if err == nil {
				addresses <- l.Addr().String()
			}
			return l, err
		}}
		ended := make(chan struct{})
		go func() {
			defer close(ended)
			if code, _, errOut := run.runContext(t, ctx, append([]string{"serve"}, strings.Fields(c.args)...)...); code != 0 {
				t.Errorf("%s: exit code %d, %q", c.args, code, errOut)
			}
		}()
		var address string
		select {
		case address = <-addresses:
		case <-ended:
			cancel()
			continue
		}
		for status, hosts := range map[int][]string{200: c.allowed, 403: c.refused} {
			for _, host := range hosts {
				req, err := http.NewRequestWithContext(t.Context(), "GET", "http://"+address+"/health", nil)
				if err != nil {
					t.Fatal(err)
				}
				req.Host = host
				resp, err := http.DefaultClient.Do(req)
				if err != nil {
					t.Fatal(err)
				}
				resp.Body.Close()
				if resp.StatusCode != status {
					t.Errorf("%q, host %q: status %d, want %d", c.args, host, resp.StatusCode, status)
				}
			}
		}
		cancel()
		<-ended
	}
}
