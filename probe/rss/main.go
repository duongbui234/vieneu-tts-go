package main

import (
	"context"
	"fmt"
	"os"
	"regexp"
	"runtime"
	"runtime/debug"
	"strings"
	"time"

	"github.com/duongbui234/vieneu-tts-go/internal/gguf"
	"github.com/duongbui234/vieneu-tts-go/internal/kernels"
	"github.com/duongbui234/vieneu-tts-go/internal/moss"
	"github.com/duongbui234/vieneu-tts-go/internal/v3turbo"
)

func must[T any](v T, err error) T {
	if err != nil {
		panic(err)
	}
	return v
}

var last = time.Now()

func show(what string) {
	var m runtime.MemStats
	runtime.ReadMemStats(&m)
	s, _ := os.ReadFile("/proc/self/status")
	x := regexp.MustCompile(`(VmHWM|VmRSS):\s+(\d+) kB`).FindAllString(string(s), -1)
	fmt.Printf("RSS %-22s %5d ms heap %4d MiB, sys %4d MiB %s\n", what, time.Since(last).Milliseconds(), m.HeapAlloc>>20, m.Sys>>20, strings.Join(strings.Fields(strings.Join(x, " ")), " "))
	last = time.Now()
}

func live(what string) {
	debug.FreeOSMemory()
	show("LIVE " + what)
}

func main() {
	dir := os.Args[1]
	f := must(gguf.Load(dir + "/q8.gguf"))
	show("read file")
	pool := kernels.NewPool(0)
	if len(os.Args) > 2 {
		live("file")
	}
	m := must(v3turbo.Load(f, pool))
	show("v3turbo.Load")
	if len(os.Args) > 2 {
		live("file+model")
	}
	c := must(moss.Load(f, pool))
	show("moss.Load")
	f = nil
	if len(os.Args) > 2 {
		live("model+codec")
	}
	p := v3turbo.Prompt{TextTokens: m.Tokenizer().Encode("sˈin tʃˈaː2w, ɗˈəɪ lˌaː2 kˈə1w nˈɔɜj ɗˈə2w t̪ˈiɛn kˌuə4 vˈaɪ nˈuː tʃˈa6j hwˈaː2n t̪wˈaː2n bˈa2ŋ ɣˈɔ.")}
	for l := range strings.Lines(string(must(os.ReadFile(dir + "/voices/xuan_vinh/ref_codes.txt")))) {
		var r [16]int32
		for i, s := range strings.Fields(l) {
			fmt.Sscan(s, &r[i])
		}
		p.RefCodes = append(p.RefCodes, r)
	}
	for _, s := range strings.Fields(strings.ReplaceAll(string(must(os.ReadFile(dir+"/voices/xuan_vinh/speaker.emb.txt"))), ",", " ")) {
		var v float32
		fmt.Sscan(s, &v)
		p.SpeakerEmb = append(p.SpeakerEmb, v)
	}
	o := v3turbo.DefaultGenerateOptions()
	frames := must(m.GenerateFrames(context.Background(), p, o))
	show("GenerateFrames")
	audio := must(c.DecodeFull(frames))
	show("DecodeFull")
	for range 5 {
		audio = must(c.DecodeFull(must(m.GenerateFrames(context.Background(), p, o))))
	}
	show("five more")
	runtime.KeepAlive(m)
	fmt.Println("RSS samples", len(audio))
}
