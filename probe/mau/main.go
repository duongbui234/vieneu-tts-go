// Mau đọc một câu, stream một câu và nhân bản giọng trong file WAV đưa vào.
package main

import (
	"context"
	"fmt"
	"log"
	"os"
	"time"

	vieneu "github.com/duongbui234/vieneu-tts-go"
)

func main() {
	if err := run(context.Background(), os.Args[1]); err != nil {
		log.Fatal(err)
	}
}

func run(ctx context.Context, clip string) error {
	// Tải model một lần, khoảng 280 MB. Lần sau chỉ kiểm lại file.
	if err := vieneu.Download(ctx, vieneu.DownloadOptions{IncludeSpeakerEncoder: true}); err != nil {
		return err
	}
	engine, err := vieneu.Open(ctx, vieneu.Options{RequireSIMD: true})
	if err != nil {
		return err
	}
	defer engine.Close()

	// 1. Đọc cả câu rồi ghi ra file.
	speech, err := engine.Synthesize(ctx, vieneu.Request{Text: "Xin chào, mình là VieNeu viết bằng Go."})
	if err != nil {
		return err
	}
	if err := save("chao.wav", speech); err != nil {
		return err
	}

	// 2. Nhân bản giọng, lưu lại để lần sau gọi bằng tên.
	data, err := os.ReadFile(clip)
	if err != nil {
		return err
	}
	voice, err := engine.CloneVoice(ctx, data)
	if err != nil {
		return err
	}
	if err := engine.SaveVoice("giong-moi", voice); err != nil {
		return err
	}

	// 3. Nhận âm thanh dần dần trong lúc model còn đang đọc.
	start, samples := time.Now(), 0
	err = engine.SynthesizeStream(ctx, vieneu.Request{Text: "Đây là giọng vừa nhân bản.", Voice: "giong-moi"}, func(c vieneu.Chunk) error {
		if c.Index == 0 {
			fmt.Println("đoạn đầu sau", time.Since(start).Round(time.Millisecond))
		}
		samples += len(c.Samples) // ở đây bạn gửi c.Samples cho loa hoặc cho client
		return nil
	})
	fmt.Println("tổng cộng", float64(samples)/48000, "giây")
	return err
}

func save(path string, speech *vieneu.Audio) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	if err := speech.WriteWAV(f); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}
