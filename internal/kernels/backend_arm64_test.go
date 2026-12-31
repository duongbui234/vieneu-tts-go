//go:build goexperiment.simd && arm64

package kernels

const (
	wantSIMD    = true
	wantBackend = "arm64-neon-archsimd"
)
