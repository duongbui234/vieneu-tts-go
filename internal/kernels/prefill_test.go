package kernels

import (
	"fmt"
	"math/rand/v2"
	"testing"

	"github.com/duongbui234/vieneu-tts-go/internal/gguf"
)

func BenchmarkPrefill200(b *testing.B) {
	rng := rand.New(rand.NewPCG(1, 1))
	var q []*gguf.Q8Matrix
	var f []*gguf.F32Matrix
	n := 0
	for range 12 {
		for _, d := range [][2]int{{768, 768}, {256, 768}, {256, 768}, {768, 768}, {3072, 768}, {3072, 768}, {768, 3072}} {
			q = append(q, randQ8(rng, d[0], d[1]))
			f = append(f, randF32(rng, d[0], d[1]))
			n += d[0] * d[1]
		}
	}
	x, y := randVec(rng, 64*3072, 1), make([]float32, 64*3072)
	for name, fn := range map[string]func(p *Pool, i, m int){
		"batched": func(p *Pool, i, m int) { MatMulQ8F32Transpose(p, x[:m*q[i].Cols], m, q[i], y[:m*q[i].Rows]) },
		"f32":     func(p *Pool, i, m int) { MatMulF32Transpose(p, x[:m*f[i].Cols], m, f[i], y[:m*f[i].Rows]) },
		"matvec": func(p *Pool, i, m int) {
			for t := range m {
				MatVecQ8F32(p, q[i], x[t*q[i].Cols:][:q[i].Cols], y[t*q[i].Rows:][:q[i].Rows])
			}
		},
	} {
		b.Run(name, func(b *testing.B) {
			benchPools(b, func(b *testing.B, p *Pool) {
				for b.Loop() {
					for _, m := range []int{64, 64, 64, 8} {
						for i := range q {
							fn(p, i, m)
						}
					}
				}
				b.ReportMetric(float64(b.N)*200*float64(n)/1e9/b.Elapsed().Seconds(), "GMAC/s")
				b.ReportMetric(float64(n)/1e6, "Mweights")
			})
		})
	}
	for _, m := range []int{1, 2, 3, 4, 8, 16} {
		for _, d := range []int{4, 6, 0} {
			for _, name := range []string{"batched", "matvec"} {
				b.Run(fmt.Sprintf("small/%dx%d/M=%d/%s", q[d].Rows, q[d].Cols, m, name), func(b *testing.B) {
					w := q[d]
					for b.Loop() {
						if name == "batched" {
							MatMulQ8F32Transpose(nil, x[:m*w.Cols], m, w, y[:m*w.Rows])
						} else {
							for t := range m {
								MatVecQ8F32(nil, w, x[t*w.Cols:][:w.Cols], y[t*w.Rows:][:w.Rows])
							}
						}
					}
					b.ReportMetric(float64(b.N)*float64(m*w.Rows*w.Cols)/1e9/b.Elapsed().Seconds(), "GMAC/s")
				})
			}
		}
	}
}
