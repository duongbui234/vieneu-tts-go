// Gọi C API của sea-g2p từ Go, so chuỗi âm với bản Python.
package main

/*
#cgo CFLAGS: -I${SRCDIR}/../../out/g2p
#cgo LDFLAGS: -L${SRCDIR}/../../out/g2p -lsea_g2p_rs
#cgo linux LDFLAGS: -Wl,-rpath,$ORIGIN
#cgo darwin LDFLAGS: -Wl,-rpath,@executable_path
#include <stdlib.h>
#include "sea_g2p.h"
*/
import "C"

import (
	"encoding/json"
	"fmt"
	"log"
	"os"
	"runtime"
	"time"
	"unsafe"
)

func main() {
	log.SetFlags(0)
	runtime.LockOSThread() // sea_g2p_last_error giữ lỗi theo luồng hệ điều hành
	if len(os.Args) != 3 {
		log.Fatal("dùng: g2p <sea_g2p.bin> <phonemes.json>")
	}
	if v := C.sea_g2p_abi_version(); v != C.SEA_G2P_ABI_VERSION {
		log.Fatalf("ABI %d, cần %d", v, C.SEA_G2P_ABI_VERSION)
	}
	b, err := os.ReadFile(os.Args[2])
	if err != nil {
		log.Fatal(err)
	}
	var cases []struct{ Text, Phonemes string }
	if err := json.Unmarshal(b, &cases); err != nil {
		log.Fatal(err)
	}

	path := C.CString(os.Args[1])
	defer C.free(unsafe.Pointer(path))
	start := time.Now()
	h := C.sea_g2p_open(path)
	if h == nil {
		log.Fatal(C.GoString(C.sea_g2p_last_error()))
	}
	defer C.sea_g2p_close(h)
	load := time.Since(start)

	same := 0
	start = time.Now()
	for _, c := range cases {
		s := C.CString(c.Text)
		p := C.sea_g2p_phonemize(h, s, 1)
		C.free(unsafe.Pointer(s))
		if p == nil {
			log.Fatal(C.GoString(C.sea_g2p_last_error()))
		}
		got := C.GoString(p)
		C.sea_g2p_string_free(p)
		if got == c.Phonemes {
			same++
		} else {
			fmt.Printf("LỆCH\n  %s\n  Go     %s\n  Python %s\n", c.Text, got, c.Phonemes)
		}
	}
	fmt.Printf("%s/%s: %d/%d câu giống hệt Python, mở %v, đọc hết %v\n",
		runtime.GOOS, runtime.GOARCH, same, len(cases), load.Round(time.Millisecond), time.Since(start).Round(time.Millisecond))
	if same != len(cases) {
		os.Exit(1)
	}
}
