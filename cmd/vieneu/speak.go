package main

import (
	"bytes"
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"time"
	"unicode/utf8"

	vieneu "github.com/duongbui234/vieneu-tts-go"
)

const textHelp = `The text is the arguments, or a UTF-8 file if that is the only argument and its
name ends in .txt, or else the standard input. If the text starts with a dash,
put -- before it.
`

const speakHelp = `Writes the speech for a text to a file, when all of it is done.
` + textHelp + `
  vieneu speak "Xin chào các bạn." --voice doan_trang --out chao.wav
  vieneu speak chuong-1.txt --speed 1.2 --out chuong-1.wav
`

const streamHelp = `Writes the speech for a text to the standard output while it is being made, as
signed 16-bit little-endian samples of one channel at 48 kHz, for a player:

  vieneu stream "Xin chào các bạn." | aplay -f S16_LE -r 48000 -c 1
  vieneu stream chuong-1.txt | ffplay -f s16le -sample_rate 48000 -nodisp -autoexit -

` + textHelp

// requestFlags adds the flags for a voice, and returns what makes a request of them and
// the text.
func (a *app) requestFlags(flags *flag.FlagSet) func(ctx context.Context, args []string) (vieneu.Request, error) {
	voice := flags.String("voice", "", "`NAME` of a voice, see \"vieneu voices\" (default xuan_vinh)")
	clip := flags.String("ref-audio", "", "`FILE.wav` with 3 to 8 s of speech, to clone its voice for this text only")
	speed := flags.Float64("speed", 1, "`FACTOR` from 0.5 to 2 (default 1)")
	seed := flags.Uint64("seed", 0, "`NUMBER` that makes the speech repeatable (default 0, for other speech each time)")
	return func(ctx context.Context, args []string) (req vieneu.Request, err error) {
		if err := checkSpeed(*speed); err != nil {
			return req, badUsage("%v", err)
		}
		if *voice != "" && *clip != "" {
			return req, badUsage("give --voice or --ref-audio, not both")
		}
		req = vieneu.Request{Voice: *voice, Speed: *speed, Seed: *seed}
		if *clip != "" {
			if req.RefAudioWAV, err = os.ReadFile(*clip); err != nil {
				return req, err
			}
		}
		req.Text, err = a.readText(ctx, args)
		return req, err
	}
}

func (a *app) readText(ctx context.Context, args []string) (string, error) {
	text, from := strings.Join(args, " "), "the text"
	switch {
	case len(args) == 0 || len(args) == 1 && args[0] == "-":
		if isTerminal(a.stdin) {
			return "", badUsage("no text: give it as an argument, as a .txt file, or through a pipe")
		}
		data, err := readAll(ctx, a.stdin)
		if err != nil {
			return "", err
		}
		text, from = string(data), "the standard input"
	case len(args) == 1 && strings.HasSuffix(text, ".txt"):
		_, err := os.Stat(text)
		if err != nil && strings.ContainsAny(text, " \n") {
			break // a sentence that ends with the name of a file
		}
		// A wrong name is an error here, as nobody wants to hear it.
		data, err := os.ReadFile(text)
		if err != nil {
			return "", err
		}
		text, from = string(data), text
	}
	if !utf8.ValidString(text) {
		return "", fmt.Errorf("%s is not UTF-8", from)
	}
	text = strings.TrimPrefix(text, "\ufeff") // from editors on Windows
	if strings.TrimSpace(text) == "" {
		return "", fmt.Errorf("%s is empty", from)
	}
	return text, nil
}

// readAll is io.ReadAll for a reader that may never end, which cannot be interrupted.
func readAll(ctx context.Context, r io.Reader) ([]byte, error) {
	var b bytes.Buffer
	done := make(chan error, 1)
	go func() {
		_, err := b.ReadFrom(r)
		done <- err
	}()
	select {
	case err := <-done:
		return b.Bytes(), err
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

func (a *app) speakCommand(flags *flag.FlagSet) func(ctx context.Context, args []string) error {
	opts, request := engineFlags(flags), a.requestFlags(flags)
	out := flags.String("out", "vieneu.wav", "`FILE` to write, or - for the standard output (default vieneu.wav)")
	format := flags.String("format", "wav", "`FORMAT` of the file, wav (default) or pcm, as from \"vieneu stream\"")
	return func(ctx context.Context, args []string) error {
		if *format != "wav" && *format != "pcm" {
			return badUsage("--format is %q, want wav or pcm", *format)
		}
		switch {
		case *out == "":
			return badUsage("--out is empty, want the name of a file")
		case *out != "-":
			if err := checkOut(*out); err != nil {
				return err
			}
		case isTerminal(a.stdout):
			return badUsage("the standard output is a terminal; give a file with --out")
		}
		req, err := request(ctx, args)
		if err != nil {
			return err
		}
		e, err := a.openEngine(ctx, opts)
		if err != nil {
			return err
		}
		defer e.Close()
		start := time.Now()
		speech, err := e.Synthesize(ctx, req)
		if err != nil {
			return err
		}
		took := time.Since(start)
		write := speech.WriteWAV
		if *format == "pcm" {
			write = func(w io.Writer) error {
				_, err := w.Write(speech.PCM16LE())
				return err
			}
		}
		if *out == "-" {
			return write(a.stdout)
		}
		if err := writeFile(*out, write); err != nil {
			return err
		}
		fmt.Fprintf(a.stderr, "%s: %.1f s of speech, made in %.1f s\n", *out, speech.Duration().Seconds(), took.Seconds())
		return nil
	}
}

// checkOut finds the usual mistakes in the name of a file before the work for it.
func checkOut(path string) error {
	info, err := os.Stat(path)
	switch {
	case errors.Is(err, fs.ErrNotExist):
		_, err = os.Stat(filepath.Dir(path))
	case err == nil && info.IsDir():
		err = fmt.Errorf("%s is a directory", path)
	case err == nil && info.Mode().IsRegular(): // as a pipe would notice
		var f *os.File
		if f, err = os.OpenFile(path, os.O_WRONLY, 0); err == nil {
			f.Close()
		}
	}
	return err
}

// writeFile writes a file under another name first where it can, so that a failure leaves
// no half file, and the old one if there is one. That keeps its permissions, and a link to
// it stays a link.
func writeFile(path string, write func(w io.Writer) error) error {
	mode := fs.FileMode(0o666)
	old, err := os.Stat(path)
	if err == nil {
		mode = old.Mode()
	}
	target, linkErr := filepath.EvalSymlinks(path)
	if _, err := os.Lstat(path); errors.Is(err, fs.ErrNotExist) {
		target, linkErr = path, nil
	}
	if mode.IsRegular() && linkErr == nil {
		temp := fmt.Sprintf("%s.tmp.%d", target, os.Getpid())
		f, err := os.OpenFile(temp, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, mode.Perm())
		if err == nil {
			err = write(f)
			if old != nil {
				f.Chmod(mode.Perm()) // what the umask has taken away; not all file systems let us
			}
			if err = errors.Join(err, f.Close()); err == nil {
				err = os.Rename(temp, target)
			}
			if err != nil {
				os.Remove(temp)
			}
			return err
		}
		if !errors.Is(err, fs.ErrPermission) && !errors.Is(err, fs.ErrNotExist) {
			return err
		}
	}
	// This is a device, a pipe (which /dev/stdout may lead to), a link to a file that does
	// not exist yet, or a file in a directory that takes no others. The file is not open
	// for reading too, as a pipe would then never say that its reader has quit.
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o666)
	if err != nil {
		return err
	}
	return errors.Join(write(f), f.Close())
}

func (a *app) streamCommand(flags *flag.FlagSet) func(ctx context.Context, args []string) error {
	opts, request := engineFlags(flags), a.requestFlags(flags)
	return func(ctx context.Context, args []string) error {
		if isTerminal(a.stdout) {
			return badUsage("the standard output is a terminal; add a player, such as: | aplay -f S16_LE -r 48000 -c 1")
		}
		req, err := request(ctx, args)
		if err != nil {
			return err
		}
		e, err := a.openEngine(ctx, opts)
		if err != nil {
			return err
		}
		defer e.Close()
		err = e.SynthesizeStream(ctx, req, func(c vieneu.Chunk) error {
			part := vieneu.Audio{Samples: c.Samples, SampleRate: c.SampleRate}
			_, err := a.stdout.Write(part.PCM16LE())
			return err
		})
		if isClosedPipe(err) { // where SIGPIPE has not ended the program
			return nil // somebody has closed the player
		}
		return err
	}
}

// isClosedPipe reports whether an error is that nobody reads a pipe any more.
func isClosedPipe(err error) bool {
	if runtime.GOOS == "windows" {
		const brokenPipe, noData = syscall.Errno(109), syscall.Errno(232) // ERROR_BROKEN_PIPE, ERROR_NO_DATA
		return errors.Is(err, brokenPipe) || errors.Is(err, noData)
	}
	return errors.Is(err, syscall.EPIPE)
}
