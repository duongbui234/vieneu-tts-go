package main

import (
	"fmt"
	"os"
	"strings"

	"github.com/duongbui234/vieneu-tts-go/internal/gguf"
)

func main() {
	f, err := gguf.Load(os.Args[1])
	if err != nil {
		panic(err)
	}
	for _, n := range f.TensorOrder {
		if strings.HasPrefix(n, "speech_tokenizer") {
			fmt.Println("TENSOR", n, f.Tensors[n].Shape, f.Tensors[n].GGMLType)
		}
	}
}
