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
	n, size := map[string]int{}, map[string]int{}
	for name, t := range f.Tensors {
		top := strings.Split(name, "/")[0]
		if t.GGMLType != gguf.TypeQ8_0 && len(t.Shape) > 1 && top == "model_weights" {
			fmt.Println("TYPES", name, t.GGMLType, t.Shape)
		}
		k := fmt.Sprintf("%s type %d rank %d", top, t.GGMLType, len(t.Shape))
		n[k]++
		size[k] += len(t.Data)
	}
	for k := range n {
		fmt.Println("TYPES", k, n[k], "tensors", size[k]>>10, "KiB")
	}
}
