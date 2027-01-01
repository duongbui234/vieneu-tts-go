//go:build linux || darwin

package kernels

import (
	"math/rand/v2"
	"slices"
	"syscall"
	"testing"
	"unsafe"

	"github.com/duongbui234/vieneu-tts-go/internal/gguf"
)

// atGuard returns a copy of s that ends where an inaccessible page begins, so
// that reading or writing past its end crashes. archsimd's own partial loads on
// AMD64 do read past it (Go 1.27.5).
func atGuard(t *testing.T, s []float32) []float32 {
	t.Helper()
	page := syscall.Getpagesize()
	size := (4*len(s) + page - 1) / page * page
	mem, err := syscall.Mmap(-1, 0, size+page, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := syscall.Munmap(mem); err != nil {
			t.Error(err)
		}
	})
	if err := syscall.Mprotect(mem[size:], syscall.PROT_NONE); err != nil {
		t.Fatal(err)
	}
	g := unsafe.Slice((*float32)(unsafe.Pointer(&mem[0])), size/4)[size/4-len(s):]
	copy(g, s)
	return g
}

func TestKernelsStayInBounds(t *testing.T) {
	rng := rand.New(rand.NewPCG(13, 14))
	for n := 1; n <= 70; n++ {
		a, b, w := randVec(rng, n, 1), randVec(rng, n, 1), randVec(rng, 5*n, 1)
		// Both runs must agree, so that the test also covers what is computed.
		var results [2][]float32
		for i := range results {
			place := slices.Clone[[]float32]
			if i == 1 {
				place = func(s []float32) []float32 { return atGuard(t, s) }
			}
			a, b, w, dst := place(a), place(b), place(w), place(a)
			res := []float32{Dot(a, b)}
			keep := func() { res = append(res, dst...) }
			Axpy(dst, a, 2)
			keep()
			RMSNorm(dst, a, b, 1e-6)
			keep()
			LayerNorm(dst, a, b, a, 1e-6)
			keep()
			SoftmaxInPlace(dst)
			keep()
			SiLUMulInPlace(dst, a)
			keep()
			GELUInPlace(dst)
			keep()
			ReLUInPlace(dst)
			keep()
			scores := place(make([]float32, 5))
			CausalAttnHead(a, w, w, dst, scores, 0, 5, n, 1)
			keep()
			y := place(make([]float32, 15))
			MatMulF32Transpose(nil, place(slices.Concat(a, b, a)), 3, &gguf.F32Matrix{Rows: 5, Cols: n, Data: w}, y)
			results[i] = append(res, y...)
		}
		if !slices.Equal(results[0], results[1]) {
			t.Errorf("n=%d: results depend on where the slices are", n)
		}
	}

	const rows, tokens = 5, 3
	for _, cols := range []int{64, 1568} { // rows of 1568 go through the batched kernel in parts
		q8, x := randQ8(rng, rows, cols), randVec(rng, tokens*cols, 1)
		bytes := atGuard(t, make([]float32, len(q8.Qs)*8))
		qs := unsafe.Slice((*[32]int8)(unsafe.Pointer(&bytes[0])), len(q8.Qs))
		copy(qs, q8.Qs)
		guarded := &gguf.Q8Matrix{Rows: rows, Cols: cols, Blocks: cols / 32, Scales: atGuard(t, q8.Scales), Qs: qs}
		want, got := make([]float32, rows), atGuard(t, make([]float32, rows))
		MatVecQ8F32(nil, q8, x[:cols], want)
		MatVecQ8F32(nil, guarded, atGuard(t, x[:cols]), got)
		if !slices.Equal(got, want) {
			t.Errorf("MatVecQ8F32 with %d columns: got %v, want %v", cols, got, want)
		}
		for m := 1; m <= tokens; m++ {
			want, got := make([]float32, m*rows), atGuard(t, make([]float32, m*rows))
			MatMulQ8F32Transpose(nil, x[:m*cols], m, q8, want)
			MatMulQ8F32Transpose(nil, atGuard(t, x[:m*cols]), m, guarded, got)
			if !slices.Equal(got, want) {
				t.Errorf("MatMulQ8F32Transpose M=%d with %d columns: got %v, want %v", m, cols, got, want)
			}
		}
	}
}
