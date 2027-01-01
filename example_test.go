package vieneu_test

import (
	"context"
	"errors"
	"log"
	"os"

	vieneu "github.com/duongbui234/vieneu-tts-go"
)

// Say a sentence with a preset voice, and then with a voice cloned from a clip.
func Example() {
	ctx := context.Background()

	// Only the first time does this download anything.
	if err := vieneu.Download(ctx, vieneu.DownloadOptions{IncludeSpeakerEncoder: true}); err != nil {
		log.Fatal(err)
	}
	engine, err := vieneu.Open(ctx, vieneu.Options{})
	if err != nil {
		log.Fatal(err)
	}
	defer engine.Close()

	say := func(path string, req vieneu.Request) error {
		speech, err := engine.Synthesize(ctx, req)
		if err != nil {
			return err
		}
		file, err := os.Create(path)
		if err != nil {
			return err
		}
		return errors.Join(speech.WriteWAV(file), file.Close())
	}
	if err := say("hello.wav", vieneu.Request{Text: "Xin chào các bạn.", Voice: "doan_trang"}); err != nil {
		log.Fatal(err)
	}

	clip, err := os.ReadFile("me.wav") // 3 to 8 seconds of speech
	if err != nil {
		log.Fatal(err)
	}
	voice, err := engine.CloneVoice(ctx, clip)
	if err != nil {
		log.Fatal(err)
	}
	if err := say("me-hello.wav", vieneu.Request{Text: "Đây là giọng của tôi.", CustomVoice: voice}); err != nil {
		log.Fatal(err)
	}
}

// Play speech while it is being made. The samples go to the standard output as 16-bit
// PCM at 48 kHz.
func ExampleEngine_SynthesizeStream() {
	ctx := context.Background()
	engine, err := vieneu.Open(ctx, vieneu.Options{})
	if err != nil {
		log.Fatal(err)
	}
	defer engine.Close()

	req := vieneu.Request{Text: "Câu đầu tiên đã phát trong khi câu sau còn đang được tạo."}
	err = engine.SynthesizeStream(ctx, req, func(c vieneu.Chunk) error {
		part := vieneu.Audio{Samples: c.Samples, SampleRate: c.SampleRate}
		_, err := os.Stdout.Write(part.PCM16LE())
		return err
	})
	if err != nil {
		log.Fatal(err)
	}
}
