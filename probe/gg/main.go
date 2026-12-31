package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"os"

	"github.com/duongbui234/vieneu-tts-go/internal/gguf"
)

func main() {
	f, err := gguf.Load(os.Args[1])
	if err != nil {
		panic(err)
	}
	w := bufio.NewWriter(os.Stdout)
	defer w.Flush()
	for _, n := range f.TensorOrder {
		t := f.Tensors[n]
		v, err := t.ToF32Slice()
		if err != nil {
			panic(err)
		}
		b := make([]byte, 0, 4*len(v))
		b, _ = binary.Append(b, binary.LittleEndian, v)
		fmt.Fprintf(w, "%s %v %x\n", n, t.Shape, sha256.Sum256(b))
	}
	for _, n := range []string{"config.json", "special_tokens_map.json", "speech_tokenizer/config.json", "tokenizer.json", "tokenizer_config.json"} {
		fmt.Fprintf(w, "EMB %s %x\n", n, sha256.Sum256(f.EmbeddedFiles[n]))
	}
}
