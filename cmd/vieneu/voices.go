package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"slices"

	vieneu "github.com/duongbui234/vieneu-tts-go"
)

const voicesHelp = `Lists the names for --voice, one on each line: first the voices that come with
the model, and then those from "vieneu clone", which are marked as custom.
`

const cloneHelp = `Stores the voice of a clip under a name, for --voice and for the server. From 3
to 8 seconds of clean speech of one person work best. The clip is a WAV file with
16-bit integers or 32-bit floats; for other files, ffmpeg can make one:

  ffmpeg -i clip.mp3 -c:a pcm_s16le clip.wav
  vieneu clone --name giong-toi clip.wav
  vieneu speak "Đây là giọng của tôi." --voice giong-toi

A name has up to 64 letters from a to z, digits, _ and -. A stored voice with the
same name is replaced. Ask people before you clone their voices.
`

func (a *app) voicesCommand(flags *flag.FlagSet) func(ctx context.Context, args []string) error {
	opts := engineFlags(flags)
	return func(ctx context.Context, args []string) error {
		if err := noArguments(args); err != nil {
			return err
		}
		e, err := a.openEngine(ctx, opts)
		if err != nil {
			return err
		}
		defer e.Close()
		voices, err := e.ListVoices()
		if err != nil {
			return err
		}
		for _, v := range voices {
			if v.Custom {
				fmt.Fprintf(a.stdout, "%s\tcustom\n", v.Name)
			} else {
				fmt.Fprintln(a.stdout, v.Name)
			}
		}
		return nil
	}
}

func (a *app) cloneCommand(flags *flag.FlagSet) func(ctx context.Context, args []string) error {
	opts := engineFlags(flags)
	name := flags.String("name", "", "`NAME` for the voice, which is required")
	return func(ctx context.Context, args []string) error {
		if len(args) != 1 {
			return badUsage("want one WAV file, got %d arguments", len(args))
		}
		if *name == "" {
			return badUsage("--name is missing")
		}
		if err := checkVoiceName(*name); err != nil {
			return badUsage("%v", err)
		}
		clip, err := os.ReadFile(args[0])
		if err != nil {
			return err
		}
		e, err := a.openEngine(ctx, opts)
		if err != nil {
			return err
		}
		defer e.Close()
		voice, err := e.CloneVoice(ctx, clip)
		if err != nil {
			return err
		}
		voices, err := e.ListVoices()
		if err != nil {
			return err
		}
		if err := e.SaveVoice(*name, voice); err != nil {
			return err
		}
		done := "saved"
		if slices.Contains(voices, vieneu.VoiceInfo{Name: *name, Custom: true}) {
			done = "replaced"
		}
		fmt.Fprintf(a.stderr, "vieneu: %s the voice %s\n", done, *name)
		return nil
	}
}
