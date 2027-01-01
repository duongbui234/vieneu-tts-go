package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"strings"
	"time"
	"unicode/utf8"

	vieneu "github.com/duongbui234/vieneu-tts-go"
)

const downloadHelp = `Gets the model, the dictionary, the voices and the files to clone voices with,
about 280 MB, from Hugging Face and GitHub. It checks what is there already and
gets only what is missing or damaged, so that it can be run again at any time.
`

func (a *app) downloadCommand(flags *flag.FlagSet) func(ctx context.Context, args []string) error {
	opts := vieneu.DownloadOptions{IncludeSpeakerEncoder: true}
	homeFlags(flags, &opts.Home, &opts.ModelVariant)
	return func(ctx context.Context, args []string) error {
		if err := noArguments(args); err != nil {
			return err
		}
		p := &progress{w: a.stderr, terminal: isTerminal(a.stderr)}
		opts.Progress = p.show
		err := a.download(ctx, opts)
		p.end()
		if err != nil {
			return err
		}
		fmt.Fprintln(a.stderr, "vieneu: all files are in place")
		return nil
	}
}

// progress shows how far a download is: on a terminal in one line that changes, and
// elsewhere, as in the log of a build, with a line from time to time.
type progress struct {
	w        io.Writer
	terminal bool
	last     time.Time // when it has shown something
	width    int       // of the line on the terminal
}

func (p *progress) show(name string, done, total int64) {
	interval := 10 * time.Second
	if p.terminal {
		interval = 100 * time.Millisecond
	}
	if time.Since(p.last) < interval {
		return
	}
	p.last = time.Now()
	line := fmt.Sprintf("%s: %d%% of %.1f MB", name, 100*done/total, float64(total)/1e6)
	if !p.terminal {
		fmt.Fprintln(p.w, line)
		return
	}
	p.width = max(p.width, utf8.RuneCountInString(line))
	fmt.Fprintf(p.w, "\r%-*s", p.width, line) // over the last one
}

// end clears the line.
func (p *progress) end() {
	if p.width > 0 {
		fmt.Fprintf(p.w, "\r%s\r", strings.Repeat(" ", p.width))
	}
}
