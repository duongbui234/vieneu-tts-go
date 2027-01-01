# CGO_ENABLED=1 is only for Go's race runtime; every other target is pure Go.
GOARCH := $(shell go env GOARCH)

SIMD_ENV := GOEXPERIMENT=simd
ifeq ($(GOARCH),amd64)
SIMD_ENV += GOAMD64=v3
endif

.PHONY: build build-arm64 test test-scalar test-race bench

build:
	CGO_ENABLED=0 $(SIMD_ENV) go build ./...
	CGO_ENABLED=0 $(SIMD_ENV) go build -o . ./cmd/vieneu

build-arm64:
	GOOS=darwin GOARCH=arm64 CGO_ENABLED=0 GOEXPERIMENT=simd go build ./...

test:
	CGO_ENABLED=0 $(SIMD_ENV) go test ./...

test-scalar:
	CGO_ENABLED=0 go test ./...

test-race:
	CGO_ENABLED=1 $(SIMD_ENV) go test -race ./...

bench:
	CGO_ENABLED=0 $(SIMD_ENV) go test -run '^$$' -bench . -benchmem ./...
