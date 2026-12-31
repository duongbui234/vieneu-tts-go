//go:build !(goexperiment.simd && (amd64.v3 || arm64))

package kernels

const (
	wantSIMD    = false
	wantBackend = "scalar"
)
