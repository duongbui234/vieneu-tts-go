// Command vieneu turns Vietnamese text into speech with the model VieNeu-TTS v3 Turbo,
// on the computer that it runs on. It is an unofficial port: the authors of VieNeu-TTS
// have no part in it.
//
//	vieneu download                                  # once, about 220 MB
//	vieneu speak "Xin chào các bạn." --out chao.wav
//	vieneu stream chuong-1.txt | aplay -f S16_LE -r 48000 -c 1
//	vieneu clone --name giong-toi clip.wav           # and then --voice giong-toi
//	vieneu voices
//	vieneu serve                                     # an HTTP API like that of OpenAI
//
// Only download uses the network. "vieneu help" and "vieneu COMMAND -h" say more.
//
// It should be built with the vector instructions of the processor, without which it is
// many times slower:
//
//	CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go build ./cmd/vieneu    # x86-64
//	CGO_ENABLED=0 GOEXPERIMENT=simd go build ./cmd/vieneu               # ARM64, such as Apple silicon
//
// # HTTP API
//
// The server of "vieneu serve" answers errors as the API of OpenAI does, with
// {"error":{"message":...,"type":...,"param":...,"code":...}}. It works on one request at
// a time, and refuses more than 32 at once with the status 503.
//
// POST /v1/audio/speech takes JSON with the text as input, of up to 50,000 characters, and
// these optional fields:
//
//   - voice is a name from /v1/voices. Without it, that is xuan_vinh.
//   - ref_audio_base64 is a WAV file in base64 with a voice to clone for this request,
//     which then ignores voice.
//   - response_format is "wav" or "pcm". The first is the default, and comes when all of it
//     is done. The second streams the speech while it is being made, as signed 16-bit
//     little-endian samples of one channel at 48 kHz. With stream set to true, only "pcm"
//     works.
//   - speed is from 0.5 to 2.
//   - seed is a whole number that makes the speech repeatable, or 0 for none.
//   - model is a name from /v1/models, which are all for the one model that the server has.
//
// It ignores other fields. If a stream fails, its connection breaks.
//
// POST /v1/voices/clone takes a form (multipart/form-data) with a name and a WAV file in
// the field file, and stores the voice under the name. A stored voice of that name is
// replaced. Both requests can have 25 MiB.
//
// GET /v1/voices, /v1/models and /health answer with JSON.
//
// There is no authentication, and no access for the pages of other web sites. A site whose
// name leads to this computer would pass for the server itself, so a request must also be
// for an IP address, localhost, a name that ends in .localhost, the host in --addr or a
// name from --allow-host. Any other Host header gets the status 403. A request without
// one, which no browser sends, is let in.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"os"
	"os/signal"
	"runtime"
	"slices"
	"strings"
	"syscall"
	"text/tabwriter"

	vieneu "github.com/duongbui234/vieneu-tts-go"
)

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	context.AfterFunc(ctx, stop) // so that a second signal ends the program at once
	a := &app{
		stdin: os.Stdin, stdout: os.Stdout, stderr: os.Stderr, download: vieneu.Download, listen: net.Listen,
		open: func(ctx context.Context, opts vieneu.Options) (engine, error) { return vieneu.Open(ctx, opts) },
	}
	os.Exit(a.run(ctx, os.Args[1:]))
}

// app is what the commands use, which is something else in tests.
type app struct {
	stdin          io.Reader
	stdout, stderr io.Writer
	open           func(ctx context.Context, opts vieneu.Options) (engine, error)
	download       func(ctx context.Context, opts vieneu.DownloadOptions) error
	listen         func(network, address string) (net.Listener, error)
}

// engine is a *vieneu.Engine outside of tests.
type engine interface {
	ttsService
	Close() error
}

// command is an entry of commands.
type command struct {
	name, args, summary string
	help                string // more about it
	// prepare adds its flags, and returns what runs it with the other arguments.
	prepare func(a *app, flags *flag.FlagSet) func(ctx context.Context, args []string) error
}

var commands = []command{
	{"download", "", "get the model files, which is needed once", downloadHelp, (*app).downloadCommand},
	{"speak", "[TEXT | FILE.txt | -]", "write speech to a file", speakHelp, (*app).speakCommand},
	{"stream", "[TEXT | FILE.txt | -]", "write speech to stdout while it is being made", streamHelp, (*app).streamCommand},
	{"voices", "", "list the voices", voicesHelp, (*app).voicesCommand},
	{"clone", "--name NAME CLIP.wav", "store the voice of a clip", cloneHelp, (*app).cloneCommand},
	{"serve", "", "run a server with an HTTP API like that of OpenAI", serveHelp, (*app).serveCommand},
}

// usageError is a mistake in the command line.
type usageError struct{ text string }

func (e usageError) Error() string { return e.text }

func badUsage(format string, args ...any) error { return usageError{fmt.Sprintf(format, args...)} }

// run runs a command and returns the exit code.
func (a *app) run(ctx context.Context, args []string) int {
	if len(args) == 0 {
		printOverview(a.stderr)
		return 2
	}
	name, args := args[0], args[1:]
	if slices.Contains([]string{"help", "-h", "-help", "--help"}, name) {
		if len(args) == 0 {
			printOverview(a.stdout)
			return 0
		}
		name, args = args[0], []string{"-h"}
	}
	i := slices.IndexFunc(commands, func(c command) bool { return c.name == name })
	if i < 0 {
		fmt.Fprintf(a.stderr, "vieneu: unknown command %q\nRun \"vieneu help\" for a list.\n", name)
		return 2
	}
	c := &commands[i]
	flags := flag.NewFlagSet(name, flag.ContinueOnError)
	flags.SetOutput(io.Discard) // the errors are returned too
	do := c.prepare(a, flags)
	args, err := parse(flags, args)
	if errors.Is(err, flag.ErrHelp) {
		c.printHelp(a.stdout, flags)
		return 0
	}
	if err == nil {
		err = do(ctx, args)
	}
	return a.report(ctx, name, err)
}

// parse reads the flags, which may also come after other arguments, and returns those.
// What follows "--" is no flag.
func parse(flags *flag.FlagSet, args []string) (others []string, err error) {
	for {
		if err := flags.Parse(args); errors.Is(err, flag.ErrHelp) {
			return nil, err
		} else if err != nil {
			return nil, usageError{err.Error()}
		}
		rest := flags.Args()
		read := len(args) - len(rest)
		if len(rest) == 0 || read > 0 && args[read-1] == "--" {
			return append(others, rest...), nil
		}
		others, args = append(others, rest[0]), rest[1:]
	}
}

// report prints an error and returns the exit code.
func (a *app) report(ctx context.Context, name string, err error) int {
	var usage usageError
	switch {
	case err == nil:
		return 0
	case errors.As(err, &usage):
		fmt.Fprintf(a.stderr, "vieneu %s: %v\nRun \"vieneu %s -h\" for help.\n", name, err, name)
		return 2
	case ctx.Err() != nil && errors.Is(err, context.Canceled):
		fmt.Fprintln(a.stderr, "vieneu: interrupted")
		return 1
	case errors.Is(err, vieneu.ErrUnknownVoice):
		err = fmt.Errorf("%w; `vieneu voices` lists the names", err)
	}
	fmt.Fprintf(a.stderr, "vieneu: %s\n", strings.TrimPrefix(err.Error(), "vieneu: "))
	return 1
}

func printOverview(w io.Writer) {
	fmt.Fprint(w, "vieneu turns Vietnamese text into speech on this computer.\n\nUsage: vieneu COMMAND [flags] [arguments]\n\n")
	table := tabwriter.NewWriter(w, 0, 0, 3, ' ', 0)
	for _, c := range commands {
		fmt.Fprintf(table, "  %s\t%s\n", c.name, c.summary)
	}
	table.Flush()
	fmt.Fprint(w, "\nStart with \"vieneu download\". Run \"vieneu COMMAND -h\" for more about a command.\n")
}

func (c *command) printHelp(w io.Writer, flags *flag.FlagSet) {
	fmt.Fprintf(w, "Usage: vieneu %s\n\n%s\nFlags:\n", strings.TrimSpace(c.name+" [flags] "+c.args), c.help)
	table := tabwriter.NewWriter(w, 0, 0, 3, ' ', 0)
	flags.VisitAll(func(f *flag.Flag) {
		// All of them begin with the value, as in "FILE to write".
		value, usage := flag.UnquoteUsage(f)
		fmt.Fprintf(table, "  --%s %s\t%s\n", f.Name, value, strings.TrimPrefix(usage, value+" "))
	})
	table.Flush()
}

// homeFlags are those that download has in common with the commands that need the model.
func homeFlags(flags *flag.FlagSet, home, variant *string) {
	flags.StringVar(home, "model-dir", "", "`DIR` of the model files and stored voices (default $VIENEU_HOME, or else in the user's cache)")
	flags.StringVar(variant, "variant", "", "`KIND` of model, q8_0 (default) or bf16, which is larger and slower")
}

func engineFlags(flags *flag.FlagSet) *vieneu.Options {
	opts := new(vieneu.Options)
	homeFlags(flags, &opts.Home, &opts.ModelVariant)
	flags.StringVar(&opts.ModelPath, "model", "", "`FILE` to use as the model (.gguf) instead of the one in --model-dir")
	flags.StringVar(&opts.DictPath, "dict", "", "`FILE` of sea-g2p (sea_g2p.bin) to use as the dictionary instead of the built-in one")
	flags.StringVar(&opts.VoicesDir, "voices-dir", "", "`DIR` to use for the voices that come with the model, instead of the ones in --model-dir")
	flags.StringVar(&opts.SpeakerEncoderPath, "speaker-encoder", "", "`FILE` to clone voices with (speaker_encoder.onnx) instead of the one in --model-dir")
	flags.IntVar(&opts.Threads, "threads", 0, "`NUMBER` of threads to compute with (default by the processor, 8 at most)")
	return opts
}

// openEngine loads the model. A build without SIMD gets a warning from the engine.
func (a *app) openEngine(ctx context.Context, opts *vieneu.Options) (engine, error) {
	e, err := a.open(ctx, *opts)
	// For a path of --model and the like, the advice is another one.
	toDownload := errors.Is(err, vieneu.ErrAssetMissing) && strings.HasSuffix(err.Error(), "`vieneu download`")
	if toDownload && (opts.Home != "" || opts.ModelVariant != "") {
		err = fmt.Errorf("%w with the same --model-dir and --variant", err)
	}
	return e, err
}

// noArguments is for the commands that have only flags.
func noArguments(args []string) error {
	if len(args) > 0 {
		return badUsage("unexpected argument %q", args[0])
	}
	return nil
}

// isTerminal reports whether a reader or writer is a terminal. On Windows the null
// device counts as one, as Go cannot tell them apart.
func isTerminal(stream any) bool {
	f, ok := stream.(*os.File)
	if !ok {
		return false
	}
	info, err := f.Stat()
	if err != nil || info.Mode()&os.ModeCharDevice == 0 {
		return false
	}
	null, err := os.Stat(os.DevNull)
	return err != nil || runtime.GOOS == "windows" || !os.SameFile(info, null)
}
