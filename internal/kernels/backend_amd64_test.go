//go:build goexperiment.simd && amd64.v3

package kernels

const (
	wantSIMD    = true
	wantBackend = "amd64-avx2-archsimd"
)
