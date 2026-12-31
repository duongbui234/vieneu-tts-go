package main

import (
	"context"
	"fmt"
	"os"

	"github.com/duongbui234/vieneu-tts-go/internal/assets"
)

func main() {
	ctx := context.Background()
	for _, v := range []string{"q8_0", "bf16"} {
		if err := assets.Download(ctx, assets.DownloadOptions{ModelVariant: v, IncludeSpeakerEncoder: true}); err != nil {
			fmt.Println("FAIL", err)
			os.Exit(1)
		}
		p, err := assets.Resolve(ctx, assets.ResolveOptions{ModelVariant: v})
		fmt.Printf("OK %s %+v %v\n", v, p, err)
	}
}
