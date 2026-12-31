# VieNeu-TTS-Go v1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `vieneu-tts-go` v1 — a 100% pure-Go (`CGO_ENABLED=0`) VieNeu-TTS v3-Turbo (48 kHz) inference engine with preset voices, pure-Go zero-shot voice cloning (MOSS Encoder + CAM++), pure-Go Vietnamese `sea-g2p`, Go SDK, CLI, and OpenAI-compatible 48 kHz HTTP server.

**Architecture:** Clean layered pure-Go module with zero C/C++/Rust runtime dependencies. Low-level `internal/*` packages isolate GGUF loading, Go 1.27 `simd/archsimd` (+ scalar fallback) kernels, audio DSP, `SEAP` v1/v2 Vietnamese G2P, CAM++ ONNX-weight execution, MOSS-Audio-Tokenizer-Nano (offline + stateful streaming KV-cache decoder & encoder), and the Qwen3 + 1-layer Acoustic v3-Turbo generator; the root `vieneu` package exposes a thread-safe serialized SDK consumed by `cmd/vieneu` (CLI + `net/http` server).

**Tech Stack:** Go `1.27.5` (`CGO_ENABLED=0`, `GOAMD64=v3 GOEXPERIMENT=simd` on AMD64, scalar fallback elsewhere), Go standard library only (zero third-party runtime dependencies).

**Spec:** `docs/superpowers/specs/2026-12-31-vieneu-tts-go-design.md`

## Global Constraints

- `go 1.27.5`, `CGO_ENABLED=0`, **zero** `cgo`, **zero** `purego`/`.so`/`.dylib`/`.dll` loading, **zero** subprocess calls to Python/Rust/ONNX Runtime/ffmpeg at runtime.
- Performance build command on AMD64: `CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go test|build ./...`; scalar build (`CGO_ENABLED=0 go test|build ./...`) must also compile and pass all correctness tests.
- Never mix scalar Go `float32` math inside `simd/archsimd` AVX2 hot loops (avoids Intel AVX-SSE transition stalls); hot GEMV/attention loops must report `0 allocs/op`.
- Performance targets on normal-load i7-12700H (`GOAMD64=v3 GOEXPERIMENT=simd`): full-utterance `RTF ≤ 0.50`; intra-sentence streaming `TTFA ≤ 500 ms` and `RTF ≤ 0.70`.
- Offline by default at runtime: `Open`, `Synthesize`, `SynthesizeStream`, `CloneVoice`, `vieneu speak`, `vieneu stream`, `vieneu serve` never make outbound network calls unless `Options.AutoDownload == true`; missing files return typed `ErrAssetMissing`.
- Pinned upstream artifacts (never committed to git): HF `pnnbao-ump/VieNeu-TTS-v3-Turbo` commit `b5daee790bf7f94da74232259b4d8388dd2b80a7` (`gguf/vieneu-v3-turbo-q8_0.gguf` SHA-256 `a60569e5d7dd6f24cbb7bb2e7c472bb988ad19563a4e78f0cc67cc53fd189bb4`, `gguf/vieneu-v3-turbo-bf16.gguf`, 25 preset voices under `gguf/voices/`, `speaker_encoder.onnx` 28,303,423 bytes) and GitHub `pnnbao97/sea-g2p` release `v0.13.1` (`sea_g2p.bin` SHA-256 `4346e690d0711ebc5231e7a42c5c88aaf6e40377e894b4617c018fd81c6f4096`).
- `.scratch/vieneu-app/prototype/doc-truyen/` and `.scratch/vieneu-app/engine/` must remain completely untouched (used read-only as offline test oracles when present locally).
- Repository license remains Apache-2.0 (`LICENSE`, `NOTICE` attributes VieNeu-TTS, MOSS-Audio-Tokenizer-Nano, `sea-g2p`, 3D-Speaker CAM++, and `VieNeu-TTS-Rust`).

## Review Focus

1. **Corrupted/truncated cached asset or interrupted download** — SHA-256 mismatch or partial file must return a descriptive error and never overwrite a valid cached file or leave a partial file at the target path (pinned in Task 1).
2. **Degenerate or unusual reference WAV & speed inputs** — non-48 kHz stereo/32-bit float WAVs, ultra-short (< 50 ms) or silent WAVs, and speed outside `[0.5, 2.0]` must return clean errors or finite audio with zero NaN/Inf/panic (pinned in Task 4).
3. **Pathological Vietnamese/mixed text inputs** — empty/whitespace text, ellipsis/punctuation-only lines (`"…..."`), emojis/CJK/control characters, unknown `[bracket]` tags, or unclosed `<en>` tags must not panic or emit out-of-range token IDs (pinned in Task 5).
4. **Concurrent requests, rapid mid-frame cancellation & back-to-back voice switching** — cancelling queued or running requests via `ctx` and switching voices across consecutive calls must leave KV-caches clean, never leak voice state across calls, and pass `go test -race` (pinned in Task 9).
5. **Hostile or malformed HTTP/CLI inputs** — path traversal in cloned voice names (`../evil`), `stream: true` with `response_format: "wav"`, unknown voices, oversized payloads, and client disconnects mid-stream must fail with `400`/`404`/`413` and never write outside the voices directory (pinned in Task 10).

## File Structure

- `go.mod` / `go.sum` — clean pure-Go `go 1.27.5` module (remove `onnxruntime_go` and `moc0/`).
- `NOTICE` / `README.md` — upstream attributions and v1 build/usage documentation.
- `internal/assets/`
  - `manifest.go` — pinned HF/GitHub URLs, 25 preset voice IDs, hardcoded SHA-256 manifest.
  - `cache.go` — offline path resolution (`VIENEU_HOME` / XDG cache / overrides), `ErrAssetMissing`, SHA-256 verification.
  - `download.go` — lockfile-guarded HTTP downloader with SHA-256 verification and atomic rename.
- `internal/gguf/`
  - `gguf.go` — GGUF v2/v3 parser (`audiocpp.tensor_names`/`ranks`/`shapes`, `audiocpp.embedded_files.*`).
  - `types.go` — `Q8Matrix` (aligned f32 scales + `[32]int8` blocks), `F32Matrix`, `F16`/`BF16` decoders.
- `internal/kernels/`
  - `pool.go` — race-free bounded-spin goroutine pool (`SpinPool`).
  - `kernels_simd.go` (`//go:build goexperiment.simd && amd64`) — AVX2+FMA `MatVecQ8F32`, `MatVecF32`, tiled `MatMulF32Transpose`, `Dot`, `Axpy`, `FastExp`, `Softmax`, `SiLU`, `GELU`, `RMSNorm`, `LayerNorm`, `RoPE`, `CausalAttention`.
  - `kernels_scalar.go` (`//go:build !(goexperiment.simd && amd64)`) — portable pure-Go scalar equivalents.
  - `conv.go` — `Conv1D`, `Conv2D`, `BatchNorm1D`, `BatchNorm2D`, `AvgPool1D` (used by CAM++).
- `internal/audio/`
  - `wav.go` — pure-Go WAV reader/writer (16-bit PCM & 32-bit float, mono/stereo mixdown) and `s16le` PCM encoding.
  - `resample.go` — pure-Go Kaiser-windowed sinc resampler.
  - `fbank.go` — pure-Go radix-2 FFT + 80-bin Kaldi log-mel filterbank (16 kHz, Povey window, per-bin mean norm).
  - `wsola.go` — pure-Go pitch-preserving speed scaling (`0.5×–2.0×`): full-buffer `TimeScale` + stateful `StreamTimeScaler`, plus chunk crossfade/pause helpers.
- `internal/g2p/`
  - `seap.go` — pure-Go `SEAP` v1/v2 binary dictionary reader (`sea_g2p.bin`).
  - `vi_normalize.go`, `vi_num.go`, `vi_datetime.go`, `vi_units.go`, `vi_misc.go`, `vi_technical.go`, `vi_tables.go` — pure-Go port of `sea-g2p` Vietnamese normalizer + embedded bigram/syllable/English-top-word tables.
  - `g2p.go` — mixed Vi–En phoneme converter (`propagate_language`, `segment_oov`, punctuation, inline emotion tags).
  - `tokenizer.go` — pure-Go ByteLevel BPE tokenizer loading embedded `tokenizer.json`.
- `internal/speaker/`
  - `onnx_weights.go` — minimal pure-Go ONNX `ModelProto`/`TensorProto` initializer extractor (reads `speaker_encoder.onnx` directly).
  - `campplus.go` — pure-Go CAM++ (`CAMPPlus`) 2D FCM + 3 dense TDNN CAM blocks + StatsPool → 192-dim speaker embedding.
- `internal/moss/`
  - `config.go` — parser for embedded `speech_tokenizer/config.json`.
  - `rlfq.go` — weight-norm (`W = g * v / ||v||_2`) RLFQ quantizer & dequantizer (16 codebooks).
  - `transformer.go` — Patch/Unpatch + Causal Transformer stages (RoPE, LayerNorm, GELU, LayerScale, sliding causal KV-cache).
  - `codec.go` — `Codec` (`DecodeFull`, `NewStreamDecoder`, `Encode`).
- `internal/v3turbo/`
  - `config.go` — parser for embedded `config.json`.
  - `backbone.go` — 12-layer Qwen3 GQA backbone + `xvec_proj` (Linear 192→768 + LayerNorm 768) + pre-allocated KV-cache.
  - `acoustic.go` — 1-layer local acoustic decoder (`slot_pos_emb [17,768]`, 16 RVQ slots, local KV-cache).
  - `sampler.go` — temperature, top-k, top-p, sliding-window repetition penalty, deterministic RNG.
  - `model.go` — prompt assembly, `GenerateFrames` (offline w/ retries) & `GenerateFramesStream` (intra-sentence, `ctx.Done()` per frame).
- Root package `vieneu` (`github.com/duongbui234/vieneu-tts-go`):
  - `types.go` — public `Options`, `Request`, `Audio`, `Chunk`, `Voice`, `VoiceInfo`, `DownloadOptions`, `ErrAssetMissing`.
  - `chunker.go` — Vietnamese sentence/clause text chunker (~220–256 chars) and ellipsis/pause handling.
  - `voices.go` — preset + custom saved voice loader/saver/validator (`ref_codes.txt` + `speaker.emb.txt`).
  - `engine.go` — `Open`, `Download`, `Engine` serialized queue, `Synthesize`, `SynthesizeStream`, `CloneVoice`, `Close`.
- `cmd/vieneu/`
  - `main.go` — CLI dispatcher (`speak`, `stream`, `clone`, `voices`, `download`, `serve`).
  - `server.go` — `net/http` OpenAI-compatible 48 kHz server (`/v1/audio/speech`, `/v1/voices/clone`, `/v1/voices`, `/v1/models`, `/health`).

---

### Task 1: Repository Cleanup & Asset Manifest / Offline Cache (`internal/assets`)

**Files:**
- Delete: `moc0/` (entire directory)
- Modify: `go.mod`, `go.sum`, `NOTICE`
- Create: `internal/assets/manifest.go`, `internal/assets/cache.go`, `internal/assets/download.go`
- Test: `internal/assets/assets_test.go`

**Interfaces:**
- Consumes: Go standard library only.
- Produces:
  - `type ErrAssetMissing struct { Name, Path string }` (`Error() string`, `errors.Is` friendly)
  - `type AssetSpec struct { ID, RelPath, URL, SHA256 string; Size int64 }`
  - `type Paths struct { Home, ModelPath, DictPath, VoicesDir, CustomVoicesDir, SpeakerEncoderPath string }`
  - `type ResolveOptions struct { Home, ModelVariant, ModelPath, DictPath, VoicesDir, SpeakerEncoderPath string; AutoDownload bool }`
  - `type DownloadOptions struct { Home, ModelVariant string; IncludeSpeakerEncoder bool; Progress func(name string, done, total int64) }`
  - `func DefaultHome() string`
  - `func PresetVoiceIDs() []string` (25 pinned IDs)
  - `func Resolve(ctx context.Context, opts ResolveOptions) (Paths, error)` (offline unless `opts.AutoDownload`; verifies local existence)
  - `func ResolveSpeakerEncoder(ctx context.Context, opts ResolveOptions) (string, error)`
  - `func Download(ctx context.Context, opts DownloadOptions) error`
  - `func VerifySHA256(path, expectedHex string) error`

- [ ] **Step 1: Remove `moc0/`, clean `go.mod`/`go.sum`, and update `NOTICE`**

Remove `moc0/` and drop `github.com/yalue/onnxruntime_go` from `go.mod` so `go.mod` contains only `module github.com/duongbui234/vieneu-tts-go` and `go 1.27.5`. Add upstream Apache-2.0 / attribution entries in `NOTICE` for VieNeu-TTS, MOSS-Audio-Tokenizer-Nano, `sea-g2p`, 3D-Speaker CAM++, and `VieNeu-TTS-Rust`.

- [ ] **Step 2: Write failing tests in `internal/assets/assets_test.go`**

```go
func TestResolveOfflineReturnsErrAssetMissing(t *testing.T) {
	_, err := Resolve(context.Background(), ResolveOptions{Home: t.TempDir()})
	var missing *ErrAssetMissing
	if !errors.As(err, &missing) {
		t.Fatalf("expected *ErrAssetMissing, got %v", err)
	}
}

func TestDownloadVerifiesSHA256AndRejectsCorruption(t *testing.T) {
	// Serve valid bytes on /good and corrupted bytes on /bad via httptest.NewServer.
	// 1. Download /good -> succeeds, file exists with exact content.
	// 2. Download /bad over existing valid file -> returns SHA-256 mismatch error
	//    AND leaves the previously valid file intact (Review Focus #1).
	// 3. Download truncated response -> returns error and leaves no target or temp file.
}

func TestPresetVoiceIDsPinned(t *testing.T) {
	ids := PresetVoiceIDs()
	if len(ids) != 25 {
		t.Fatalf("want 25 preset voices, got %d", len(ids))
	}
}
```

- [ ] **Step 3: Run test to verify it fails**

Run: `CGO_ENABLED=0 go test ./internal/assets -v`
Expected: FAIL (`undefined: Resolve`, etc.)

- [ ] **Step 4: Implement `manifest.go`, `cache.go`, and `download.go` in `internal/assets/`**

Pin HF commit `b5daee790bf7f94da74232259b4d8388dd2b80a7` (`vieneu-v3-turbo-q8_0.gguf` SHA-256 `a60569e5d7dd6f24cbb7bb2e7c472bb988ad19563a4e78f0cc67cc53fd189bb4`, `vieneu-v3-turbo-bf16.gguf`, `speaker_encoder.onnx`, and all 25 preset voice IDs from `gguf/voices/` — populate the remaining pinned LFS SHA-256s directly from HF commit `b5daee790bf7f94da74232259b4d8388dd2b80a7`'s `lfs.oid` metadata) plus `https://github.com/pnnbao97/sea-g2p/releases/download/v0.13.1/sea_g2p.bin` (SHA-256 `4346e690d0711ebc5231e7a42c5c88aaf6e40377e894b4617c018fd81c6f4096`). Download to `<target>.tmp.<pid>` under an exclusive lock file, stream-hash SHA-256 while writing, reject mismatch and remove temp file before atomic `os.Rename`.

- [ ] **Step 5: Run tests to verify pass**

Run: `CGO_ENABLED=0 go test -race ./internal/assets -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add -A moc0 go.mod go.sum NOTICE internal/assets
git commit -m "feat(assets): clean up moc0 and add pinned offline-first asset manifest and cache"
```

---

### Task 2: Pure-Go GGUF v2/v3 Reader (`internal/gguf`)

**Files:**
- Create: `internal/gguf/gguf.go`, `internal/gguf/types.go`
- Test: `internal/gguf/gguf_test.go`

**Interfaces:**
- Consumes: Go standard library.
- Produces:
  - `const (TypeF32 uint32 = 0; TypeF16 uint32 = 1; TypeQ8_0 uint32 = 8; TypeBF16 uint32 = 30)`
  - `type Tensor struct { Name string; Shape []int; GGMLType uint32; Data []byte }`
  - `func (t *Tensor) NumElems() int`
  - `type File struct { Architecture, WeightType string; EmbeddedFiles map[string][]byte; Tensors map[string]*Tensor; TensorOrder []string }`
  - `func Load(path string) (*File, error)`
  - `func Parse(raw []byte) (*File, error)`
  - `type Q8Matrix struct { Rows, Cols, Blocks int; Scales []float32; Qs [][32]int8 }`
  - `type F32Matrix struct { Rows, Cols int; Data []float32 }`
  - `func (t *Tensor) ToQ8Matrix() (*Q8Matrix, error)`
  - `func (t *Tensor) ToF32Matrix() (*F32Matrix, error)`
  - `func (t *Tensor) ToF32Slice() ([]float32, error)`
  - `func F16ToF32(h uint16) float32` / `func BF16ToF32(h uint16) float32`

- [ ] **Step 1: Write failing tests in `internal/gguf/gguf_test.go`**

```go
func TestParseSyntheticGGUFv3(t *testing.T) {
	// Build an in-memory GGUF v3 buffer containing:
	// - general.architecture="audiocpp", audiocpp.weight_type="q8_0"
	// - audiocpp.embedded_files.{names,offsets,data} with "config.json"
	// - audiocpp.tensor_names/ranks/shapes overriding a short alias
	// - 1 Q8_0 tensor [2, 32], 1 F16 tensor [4], 1 BF16 tensor [4], 1 F32 tensor [4]
	// Assert Parse succeeds, canonical names/shapes match, ToQ8Matrix/ToF32Slice match exact values.
}

func TestParseRejectsTruncatedAndBadMagic(t *testing.T) {
	// Bad magic, unsupported version 99, truncated tensor slice -> all return errors without panic.
}

func TestLoadLocalQ8GGUFIfPresent(t *testing.T) {
	// If .scratch/vieneu-app/engine/q8.gguf exists: Load it, assert 539 tensors, 5 embedded files,
	// and backbone Q8_0 tensor "model_weights/semantic_backbone.layers.0.mlp.gate_proj.weight" has shape [3072, 768].
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `CGO_ENABLED=0 go test ./internal/gguf -v`
Expected: FAIL

- [ ] **Step 3: Implement `internal/gguf/gguf.go` and `internal/gguf/types.go`**

Support all GGUF value types (`0..12`), `general.alignment` (default 32), `audiocpp.tensor_names`/`tensor_ranks`/`tensor_shapes`, `audiocpp.embedded_files.*`, IEEE-754 F16 (including subnormals) and BF16 conversion, and aligned unpacking of `Q8_0` (34 bytes/block: f16 scale + 32 int8) into `Q8Matrix`. Validate every slice offset against `len(raw)` to prevent out-of-bounds panics.

- [ ] **Step 4: Run tests to verify pass**

Run: `CGO_ENABLED=0 go test -race ./internal/gguf -v`
Expected: PASS (including `TestLoadLocalQ8GGUFIfPresent` on this machine)

- [ ] **Step 5: Commit**

```bash
git add internal/gguf
git commit -m "feat(gguf): add pure-Go GGUF v2/v3 parser and Q8_0/F16/BF16 tensor decoders"
```

---

### Task 3: Pure-Go Compute Kernels & Worker Pool (`internal/kernels`)

**Files:**
- Create: `internal/kernels/pool.go`, `internal/kernels/kernels_simd.go`, `internal/kernels/kernels_scalar.go`, `internal/kernels/conv.go`
- Test: `internal/kernels/kernels_test.go`

**Interfaces:**
- Consumes: `internal/gguf` (`*gguf.Q8Matrix`, `*gguf.F32Matrix`).
- Produces:
  - `type Pool struct{ ... }` (`NewPool(threads int) *Pool`, `(p *Pool) Run(fn func(workerID, numWorkers int))`, `(p *Pool) Threads() int`, `(p *Pool) Close()`)
  - `func MatVecQ8F32(p *Pool, w *gguf.Q8Matrix, x, y []float32)` (exact FP32 activation × Q8_0 weights)
  - `func MatVecF32(p *Pool, w *gguf.F32Matrix, x, y []float32)`
  - `func MatMulF32Transpose(p *Pool, x []float32, M int, w *gguf.F32Matrix, y []float32)` (`Y[M,N] = X[M,K] * W[N,K]^T`)
  - `func Dot(a, b []float32) float32`
  - `func Axpy(dst, src []float32, scale float32)`
  - `func RMSNorm(dst, x, weight []float32, eps float32)`
  - `func LayerNorm(dst, x, weight, bias []float32, eps float32)`
  - `func ApplyRoPEHalfSplit(vec []float32, headDim, pos int, theta float64)`
  - `func ApplyRoPEInterleaved(vec []float32, headDim, pos int, maxPeriod float64)`
  - `func SoftmaxInPlace(x []float32)` (uses vectorized fast-exp in SIMD build)
  - `func SiLUMulInPlace(gate, up []float32)` (SwiGLU `silu(gate) * up`)
  - `func GELUInPlace(x []float32)` (exact erf / tanh matching MOSS PyTorch GELU)
  - `func CausalAttnHead(q, kBuf, vBuf, out, scores []float32, kStart, kEnd, headDim int, scale float32)`
  - `func Conv1D(in []float32, inC, inT int, w, bias []float32, outC, kSize, stride, pad, dilation, groups int, out []float32)`
  - `func Conv2D(in []float32, inC, inH, inW int, w, bias []float32, outC, kH, kW, sH, sW, pH, pW int, out []float32)`
  - `func BatchNorm1D(x []float32, C, T int, weight, bias, mean, variance []float32, eps float32)`
  - `func BatchNorm2D(x []float32, C, H, W int, weight, bias, mean, variance []float32, eps float32)`

- [ ] **Step 1: Write failing tests in `internal/kernels/kernels_test.go`**

```go
func TestSIMDMatchesScalarParity(t *testing.T) {
	// Test MatVecQ8F32 (cols=768, rows=3072), MatVecF32, MatMulF32Transpose (M=64, K=256, N=1024),
	// Dot, Axpy, RMSNorm, LayerNorm, SoftmaxInPlace, SiLUMulInPlace, GELUInPlace, CausalAttnHead.
	// Assert maxAbs < 1e-4 (1e-5 for linear ops) and cosine >= 0.999999 against reference scalar math.
}

func TestHotKernelsZeroAllocs(t *testing.T) {
	// testing.AllocsPerRun == 0 for MatVecQ8F32 (single-thread and pool), MatVecF32,
	// MatMulF32Transpose, Dot, Axpy, SoftmaxInPlace, CausalAttnHead.
}

func TestPoolRaceAndClose(t *testing.T) {
	// 200 concurrent Pool.Run cycles across 8 workers verifying exact row coverage + clean Close under -race.
}

func TestConvAndBatchNorm(t *testing.T) {
	// Verify Conv1D (dilation=2, pad=2, groups=1 & groups=2), Conv2D (stride=2, pad=1),
	// BatchNorm1D and BatchNorm2D against hand-computed reference outputs.
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go test ./internal/kernels -v`
Expected: FAIL

- [ ] **Step 3: Implement `pool.go`, `kernels_simd.go`, `kernels_scalar.go`, and `conv.go`**

Implement `kernels_simd.go` (`//go:build goexperiment.simd && amd64`) strictly without scalar `float32` arithmetic inside AVX2 vector loops:
- `MatVecQ8F32`: 2-row unrolled `Int8x32 -> Int16x16 -> Int32x8 -> Float32x8.MulAdd` (zero activation quantization error).
- `MatMulF32Transpose`: 4×4 or 2×4 register-tiled AVX2+FMA microkernel over `M` and `N`.
- `FastExp` / `SoftmaxInPlace` / `SiLUMulInPlace` / `GELUInPlace`: AVX2 `Float32x8` Cephes/Estrin degree-5 polynomial `exp2` (eliminating scalar `math.Exp` bottleneck identified in spike).
- `Pool`: atomic generation counter + bounded hot spin (~8000 iters) + `sync.Cond` park when idle (`waiters` atomic avoids missed wakeups and keeps hot path lock-free).
- `kernels_scalar.go` (`//go:build !(goexperiment.simd && amd64)`): exact portable fallback with identical exported signatures.

- [ ] **Step 4: Run tests under BOTH SIMD and scalar builds**

Run: `CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go test -race ./internal/kernels -v && CGO_ENABLED=0 go test ./internal/kernels -v`
Expected: PASS on both builds, `0 allocs/op` confirmed.

- [ ] **Step 5: Commit**

```bash
git add internal/kernels
git commit -m "feat(kernels): add Go 1.27 archsimd AVX2+FMA kernels, scalar fallback, and SpinPool"
```

---

### Task 4: Pure-Go Audio DSP (`internal/audio`)

**Files:**
- Create: `internal/audio/wav.go`, `internal/audio/resample.go`, `internal/audio/fbank.go`, `internal/audio/wsola.go`
- Test: `internal/audio/audio_test.go`

**Interfaces:**
- Consumes: Go standard library.
- Produces:
  - `func ReadWAV(r io.Reader) (samples []float32, sampleRate int, err error)` (supports 16-bit PCM & 32-bit IEEE float, mono/stereo mixdown to mono `[-1, 1]`)
  - `func WriteWAV16(w io.Writer, samples []float32, sampleRate int) error`
  - `func EncodePCM16LE(dst []byte, samples []float32) []byte`
  - `func ResampleSinc(in []float32, srcRate, dstRate int) []float32`
  - `func KaldiFbank80(wav16k []float32) (frames int, feats []float32, err error)` (16 kHz, 25 ms/10 ms, pre-emphasis 0.97, Povey window, 20–8000 Hz, 80 mel bins, per-bin mean subtraction)
  - `func TimeScale(samples []float32, sampleRate int, speed float64) ([]float32, error)` (`speed` in `[0.5, 2.0]`, identity copy at `1.0`)
  - `type StreamTimeScaler struct{ ... }` (`NewStreamTimeScaler(sampleRate int, speed float64) (*StreamTimeScaler, error)`, `Push(chunk []float32) []float32`, `Flush() []float32`)
  - `func CrossfadeAppend(dst, next []float32, fadeSamples int) []float32`

- [ ] **Step 1: Write failing tests in `internal/audio/audio_test.go`**

```go
func TestWAVRoundTripMonoStereoAndFloat32(t *testing.T) {
	// Round-trip 48 kHz mono PCM16, decode 8 kHz stereo float32 WAV -> mono average, reject truncated header.
}

func TestResampleSincAndKaldiFbank(t *testing.T) {
	// Resample 48 kHz 440 Hz sine -> 16 kHz (assert length ratio 1/3 and peak frequency ~440 Hz).
	// Run KaldiFbank80 on 1.0 s 16 kHz sine -> assert frames == 98, len(feats) == 98*80,
	// per-bin mean is ~0 (< 1e-5), and all values finite.
}

func TestTimeScaleAndStreamTimeScaler(t *testing.T) {
	// On 2 s voiced synthetic waveform (150 Hz glottal pulse train @ 48 kHz):
	// - speed=1.0 returns exact samples.
	// - speed=1.5 produces ~0.67x length; speed=0.75 produces ~1.33x length; pitch period preserved.
	// - StreamTimeScaler fed in 3840-sample (80 ms) chunks matches length ratio with zero clicks/NaN.
}

func TestDegenerateWAVAndSpeedInputs(t *testing.T) {
	// Review Focus #2:
	// - Speed 0.49 and 2.01 -> return error; speed 0.5 and 2.0 -> succeed with finite output.
	// - Ultra-short (< 25 ms) audio to KaldiFbank80 -> returns descriptive error, no panic.
	// - All-zero silence to TimeScale and KaldiFbank80 -> returns finite values (no NaN/Inf).
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `CGO_ENABLED=0 go test ./internal/audio -v`
Expected: FAIL

- [ ] **Step 3: Implement `wav.go`, `resample.go`, `fbank.go`, and `wsola.go`**

Match `VieNeu-TTS-Rust`'s `ort_runtime.rs` (`kaldi_fbank` with Povey window `pow(0.5 - 0.5*cos(2πn/(N-1)), 0.85)`, frame length 400, shift 160, FFT size 512, pre-emphasis 0.97, DC removal, mel 20–8000 Hz, log energy floor `1e-10`, per-mel-bin mean norm) and `wsola.rs` (monotonic forward-cursor TD-PICOLA / WSOLA pitch-period overlap-add, supporting both batch and streaming chunk push/flush).

- [ ] **Step 4: Run tests to verify pass**

Run: `CGO_ENABLED=0 go test -race ./internal/audio -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add internal/audio
git commit -m "feat(audio): add pure-Go WAV, sinc resampler, Kaldi 80-bin fbank, and streaming WSOLA"
```

---

### Task 5: Pure-Go `SEAP` v1/v2 Dictionary, Vietnamese `sea-g2p` Port & GGUF Tokenizer (`internal/g2p`)

**Files:**
- Create: `internal/g2p/seap.go`, `internal/g2p/vi_tables.go`, `internal/g2p/vi_num.go`, `internal/g2p/vi_datetime.go`, `internal/g2p/vi_units.go`, `internal/g2p/vi_misc.go`, `internal/g2p/vi_technical.go`, `internal/g2p/vi_normalize.go`, `internal/g2p/g2p.go`, `internal/g2p/tokenizer.go`
- Test: `internal/g2p/g2p_test.go`

**Interfaces:**
- Consumes: Go standard library (`golang.org/x/text` NOT needed — implement NFC/NFD Vietnamese diacritic normalization cleanly in stdlib or small Unicode NFC table covering Latin/Vietnamese combining marks).
- Produces:
  - `type Dict struct{ ... }` (`OpenDict(path string) (*Dict, error)`, `(d *Dict) LookupMerged(word string) (string, bool)`, `(d *Dict) LookupCommon(word string) (vi, en string, ok bool)`, `(d *Dict) Close() error`)
  - `type Pipeline struct{ ... }` (`NewPipeline(dictPath string) (*Pipeline, error)`, `(p *Pipeline) Normalize(text string) string`, `(p *Pipeline) Phonemize(text string) string`, `(p *Pipeline) Close() error`)
  - `type Tokenizer struct{ ... }` (`LoadTokenizer(tokenizerJSON []byte) (*Tokenizer, error)`, `(t *Tokenizer) Encode(text string) []int32`, `(t *Tokenizer) TokenID(tok string) (int32, bool)`, `(t *Tokenizer) VocabSize() int`)

- [ ] **Step 1: Write failing tests in `internal/g2p/g2p_test.go`**

```go
func TestSEAPv2SyntheticDict(t *testing.T) {
	// Build a minimal SEAP v2 binary with 3 merged entries + 1 common (vi, en) entry -> OpenDict & verify binary search.
}

func TestVietnameseNormalizationAndG2P(t *testing.T) {
	// Test numbers ("125.000đ", "2026"), dates/times ("31/12/2026", "14h30"), units ("50km/h", "25°C"),
	// abbreviations ("TP.HCM", "VNĐ"), mixed En-Vi ("chạy model trên CPU và API"),
	// and emotion cues ("[cười]", "[hắng giọng]").
}

func TestPathologicalTextInputs(t *testing.T) {
	// Review Focus #3:
	// "", "   \t\n", "…...", "😀🚀你好\x00\x07", "[unknown_tag]", "<en>unclosed", 10000-char unpunctuated string
	// -> Normalize, Phonemize, and Tokenizer.Encode never panic and all returned token IDs are in [0, VocabSize).
}

func TestTokenizerMatchesEmbeddedGGUF(t *testing.T) {
	// If .scratch/vieneu-app/engine/q8.gguf & sea_g2p.bin exist:
	// Load embedded tokenizer.json (419 vocab, 119 merges) and sea_g2p.bin;
	// Verify Encode handles special tokens (<|bos|>=1, <|emotion_0|>=8) and Vietnamese IPA strings deterministically.
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `CGO_ENABLED=0 go test ./internal/g2p -v`
Expected: FAIL

- [ ] **Step 3: Port `sea-g2p` Vietnamese pipeline (`SEAP` reader, normalizers, bigram/top-word tables, G2P) and ByteLevel BPE tokenizer**

Port directly from `pnnbao97/sea-g2p` v0.13.1 / `VieNeu-TTS-Rust/crates/sea-g2p/src/{core/dict.rs,punc.rs,g2p/mod.rs,lang/vi/*,lang/en/top_words.rs}`:
- `seap.go`: read `SEAP` v1 (32-byte header) and v2 (48-byte header) via `os.ReadFile`, binary-search `merged` & `common` sorted offset tables.
- `vi_*.go` & `g2p.go`: exact Vietnamese normalization order (technical/URLs → dates/times → units → currency/misc → numbers → punctuation), `propagate_language` nearest-anchor disambiguation, and DP `segment_oov` with `EN_TOP_WORDS` and `VI_BIGRAMS`. Preserve recognized inline emotion cues (`[cười]`, `[hắng giọng]`, etc.) verbatim as their `<|emotion_N|>` special token strings (matching `VieNeu-TTS-Rust`'s cue map) so `Tokenizer.Encode` turns them directly into special token IDs `8..15`.
- `tokenizer.go`: parse `tokenizer.json` (`model.vocab`, `model.merges`, `added_tokens`), implement exact GPT-2/Qwen ByteLevel mapping + pretokenizer split loop (handling `\s+(?!\S)` directly in Go without RE2 lookahead) + BPE greedy merge rank pass.

- [ ] **Step 4: Run unit tests AND offline differential parity check against `.scratch/vieneu-app/engine/libsea_g2p_rs.so`**

Run: `CGO_ENABLED=0 go test -race ./internal/g2p -v`
Also run a one-off Python/ctypes oracle script (in `/tmp`, deleted after verification) feeding 50 diverse Vietnamese + En–Vi sentences through `.scratch/vieneu-app/engine/libsea_g2p_rs.so` and comparing with `go test` output; fix any normalization or OOV divergence until 100% parity on the corpus.
Expected: PASS, 50/50 exact parity.

- [ ] **Step 5: Commit**

```bash
git add internal/g2p
git commit -m "feat(g2p): port Vietnamese sea-g2p, SEAP v2 reader, and GGUF BPE tokenizer to pure Go"
```

---

### Task 6: Pure-Go CAM++ Speaker Encoder (`internal/speaker`)

**Files:**
- Create: `internal/speaker/onnx_weights.go`, `internal/speaker/campplus.go`
- Test: `internal/speaker/speaker_test.go`

**Interfaces:**
- Consumes: `internal/audio` (`ResampleSinc`, `KaldiFbank80`), `internal/kernels` (`Conv1D`, `Conv2D`, `BatchNorm1D`, `BatchNorm2D`, `MatVecF32`, `Pool`).
- Produces:
  - `type Encoder struct{ ... }`
  - `func LoadONNX(path string, pool *kernels.Pool) (*Encoder, error)`
  - `func (e *Encoder) Extract(samples []float32, sampleRate int) ([]float32, error)` (returns `[192]float32` speaker embedding; caps input to 30 s)

- [ ] **Step 1: Write failing tests in `internal/speaker/speaker_test.go`**

```go
func TestParseONNXInitializersSynthetic(t *testing.T) {
	// Build minimal ONNX ModelProto wire bytes with 2 Float32 TensorProtos (1 raw_data, 1 float_data)
	// -> verify parseONNXInitializers extracts exact tensor names, dims, and float32 values.
}

func TestCAMPPForwardShapeAndDeterminism(t *testing.T) {
	// Construct tiny synthetic CAM++ weights or load local speaker_encoder.onnx if cached:
	// Verify Extract returns 192 finite float32 values, deterministic across 2 runs,
	// and when reference voice WAV + speaker.emb.txt are present in .scratch/vieneu-app/engine/,
	// cosine similarity vs upstream speaker_encoder.onnx output >= 0.9999.
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `CGO_ENABLED=0 go test ./internal/speaker -v`
Expected: FAIL

- [ ] **Step 3: Implement `onnx_weights.go` and `campplus.go`**

- `onnx_weights.go`: minimal protobuf wire reader parsing `ModelProto` field 7 (`graph`) → field 5 (`initializer` `TensorProto`: field 1 `dims`, field 2 `data_type`, field 4 `float_data`, field 8 `name`, field 9 `raw_data`). Fold `BatchNorm` (`weight`, `bias`, `running_mean`, `running_var`, `eps=1e-5`) cleanly or apply via `kernels.BatchNorm*`.
- `campplus.go`: implement exact 3D-Speaker **CAM++ (`CAMPPlus`)** matching the 617 initializers of `speaker_encoder.onnx`:
  1. `head` (2D FCM front-end: initial Conv2D + 4 residual BasicResBlock 2D blocks + flatten freq×channel to 1D)
  2. `xvector.tdnn` (initial Conv1D + BN + ReLU)
  3. `xvector.block1..block3` (Dense TDNN blocks with `cam_layer`: global mean + fixed-segment average pool + linear1/ReLU/linear2/Sigmoid context-aware mask applied to `linear_local`) interleaved with `xvector.transit1..transit3`
  4. `xvector.out_nonlinear` (BN + ReLU) → `StatsPool` (per-channel mean + std over time) → `xvector.dense` (Linear → 192-dim output).
- Cap input audio to 30 s, resample mono to 16 kHz via `audio.ResampleSinc`, compute 80-bin fbank via `audio.KaldiFbank80`, run CAM++ forward pass.

- [ ] **Step 4: Run tests and verify parity against real `speaker_encoder.onnx`**

Run: `CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go test -race ./internal/speaker -v`
Verify cosine similarity ≥ 0.9999 against upstream ONNX Runtime on a sample WAV from `.scratch/vieneu-app/engine/nghe-thu/xuan_vinh.wav` (using a temporary Python check deleted afterward).
Expected: PASS, cosine ≥ 0.9999.

- [ ] **Step 5: Commit**

```bash
git add internal/speaker
git commit -m "feat(speaker): add pure-Go ONNX initializer reader and CAM++ speaker encoder"
```

---

### Task 7: Pure-Go MOSS-Audio-Tokenizer-Nano Codec (`internal/moss`)

**Files:**
- Create: `internal/moss/config.go`, `internal/moss/rlfq.go`, `internal/moss/transformer.go`, `internal/moss/codec.go`
- Test: `internal/moss/moss_test.go`

**Interfaces:**
- Consumes: `internal/gguf` (`*gguf.File`), `internal/kernels` (`Pool`, `MatMulF32Transpose`, `LayerNorm`, `ApplyRoPEInterleaved`, `GELUInPlace`, `CausalAttnHead`).
- Produces:
  - `type Codec struct{ ... }`
  - `func Load(g *gguf.File, pool *kernels.Pool) (*Codec, error)`
  - `func (c *Codec) SampleRate() int` (48000)
  - `func (c *Codec) DownsampleRate() int` (3840)
  - `func (c *Codec) DecodeFull(codes [][16]int32) ([]float32, error)` (returns 48 kHz mono float32 mixdown)
  - `type StreamDecoder struct{ ... }`
  - `func (c *Codec) NewStreamDecoder() *StreamDecoder`
  - `func (sd *StreamDecoder) DecodeChunk(codes [][16]int32) ([]float32, error)` (stateful 4-stage sliding causal KV-cache)
  - `func (sd *StreamDecoder) Reset()`
  - `func (c *Codec) Encode(samples48k []float32) ([][16]int32, error)` (caps ≤ 8 s = 384,000 samples, returns `[T, 16]` RVQ codes)

- [ ] **Step 1: Write failing tests in `internal/moss/moss_test.go`**

```go
func TestWeightNormRLFQAndPatchTransform(t *testing.T) {
	// Verify weight-norm folding W = g * v / ||v||_2 matches reference values,
	// and PatchedPretransform forward/inverse (patch_size 4, 2, 240) round-trips identically.
}

func TestMOSSDecodeFullAndStreamParity(t *testing.T) {
	// If .scratch/vieneu-app/engine/q8.gguf & voices/xuan_vinh/ref_codes.txt exist:
	// 1. DecodeFull(refCodes) returns len == len(refCodes)*3840 finite mono samples.
	// 2. NewStreamDecoder fed in 8-frame chunks matches DecodeFull with cosine >= 0.999
	//    and no boundary discontinuity spikes across chunk edges.
	// 3. Encode(DecodeFull(refCodes)) returns valid [T, 16] codes in [0, 1024).
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go test ./internal/moss -v`
Expected: FAIL

- [ ] **Step 3: Implement `config.go`, `rlfq.go`, `transformer.go`, and `codec.go`**

- Parse `speech_tokenizer/config.json` from `g.EmbeddedFiles`.
- Fold PyTorch `weight_norm` tensors (`parametrizations.weight.original0` `[out,1,1]` and `original1` `[out,in,1]`) at load time into standard `F32Matrix` weights (`W[o] = g[o] * v[o] / ||v[o]||_2`).
- Implement `Decoder` (RLFQ dequantize across 16 codebooks → `output_proj` → 4 stages: `patch 4 → 4L@50Hz (ctx 10s = 500) → patch 2 → 2L@100Hz (ctx 8s = 800) → patch 2 → 2L@200Hz (ctx 6s = 1200) → patch 2 → 4L@400Hz (ctx 4s = 1600) → patch 240 → stereo interleave → mono mixdown`).
- Implement `StreamDecoder` maintaining a sliding causal ring/window KV-cache per layer of each of the 4 stages, bounded to `context_duration * stageHz` tokens.
- Implement `Encoder` (mono→2ch interleave → symmetric 4 encoder stages `encoder.0..8` → `input_proj` → greedy residual L2-nearest quantization across 16 codebooks).

- [ ] **Step 4: Run tests and verify waveform parity against reference MOSS decode**

Run: `CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go test -race ./internal/moss -v`
Verify decoded waveform from `voices/xuan_vinh/ref_codes.txt` matches `VieNeu-TTS-Rust` / `audio.cpp` decoded waveform (cosine ≥ 0.999) and benchmark 25-frame decode latency.
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add internal/moss
git commit -m "feat(moss): implement pure-Go MOSS-Audio-Tokenizer-Nano offline/streaming decoder and encoder"
```

---

### Task 8: Pure-Go VieNeu v3-Turbo Model (`internal/v3turbo`)

**Files:**
- Create: `internal/v3turbo/config.go`, `internal/v3turbo/backbone.go`, `internal/v3turbo/acoustic.go`, `internal/v3turbo/sampler.go`, `internal/v3turbo/model.go`
- Test: `internal/v3turbo/v3turbo_test.go`

**Interfaces:**
- Consumes: `internal/gguf` (`*gguf.File`), `internal/kernels` (`Pool`, `MatVecQ8F32`, `MatVecF32`, `RMSNorm`, `LayerNorm`, `ApplyRoPEHalfSplit`, `SiLUMulInPlace`, `SoftmaxInPlace`, `CausalAttnHead`).
- Produces:
  - `type GenerateOptions struct { Temperature, TopP, RepetitionPenalty float32; TopK, RepWindow, MaxFrames int; Seed uint64; EmotionID int32; StyleID int32 }`
  - `type Prompt struct { TextTokens []int32; RefCodes [][16]int32; SpeakerEmb []float32 }`
  - `type Model struct{ ... }`
  - `func Load(g *gguf.File, pool *kernels.Pool) (*Model, error)`
  - `func (m *Model) GenerateFrames(ctx context.Context, p Prompt, opts GenerateOptions) ([][16]int32, error)` (offline mode with short-clip & max-length retry safeguards)
  - `func (m *Model) GenerateFramesStream(ctx context.Context, p Prompt, opts GenerateOptions, onFrame func(frame [16]int32) error) error` (intra-sentence streaming mode without mid-sentence retries; checks `ctx.Done()` every frame)

- [ ] **Step 1: Write failing tests in `internal/v3turbo/v3turbo_test.go`**

```go
func TestSamplerDeterminismAndConstraints(t *testing.T) {
	// Temperature=0 -> argmax; fixed seed -> identical sequence; top-k=1 -> argmax;
	// repetition penalty reduces probability of tokens inside RepWindow.
}

func TestGenerateFramesGreedyAndCancel(t *testing.T) {
	// If .scratch/vieneu-app/engine/q8.gguf & voices/xuan_vinh/ exist:
	// 1. Fixed seed + fixed prompt tokens produce identical [N][16]int32 frames across 2 runs.
	// 2. GenerateFramesStream with ctx cancelled after 3 frames returns context.Canceled in < 100 ms.
	// 3. Subsequent call after cancellation produces bit-identical frames (no stale KV-cache bleed).
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go test ./internal/v3turbo -v`
Expected: FAIL

- [ ] **Step 3: Implement `config.go`, `backbone.go`, `acoustic.go`, `sampler.go`, and `model.go`**

- Parse embedded `config.json` dynamically (`hidden_size=768`, `num_hidden_layers=12`, `num_attention_heads=12`, `num_key_value_heads=4`, `head_dim=64`, `local_num_hidden_layers=1`, `local_num_attention_heads=8`, `n_vq=16`, `audio_vocab_size=1024`, special token IDs `0..25`).
- `xvec_proj`: `Linear(192→768)` (`xvec_proj.0`) followed by `LayerNorm(768)` (`xvec_proj.1`).
- `backbone.go`: pre-allocated KV-cache `[12][maxPos][4][64]`, per-head QK-RMSNorm, half-split RoPE, SwiGLU MLP, `MatVecQ8F32` (for Q8_0 GGUF) or `MatVecF32` (for BF16 GGUF).
- `acoustic.go`: 1-layer local transformer (`slot_pos_emb [17, 768]`, QKV `[2304, 768]`, 8 heads × 96 dim, QK-RMSNorm, SwiGLU `2048`), autoregressive across 16 RVQ slots using `audio_embeddings.0..15 [1024, 768]` (tied output heads).
- `model.go`: exact VieNeu v3-Turbo prompt layout (matching `VieNeu-TTS-Rust`'s `candle_v3_turbo.rs` token ordering and audio ref code embedding sum); `GenerateFrames` includes short-clip / max-length retry safeguards; `GenerateFramesStream` skips mid-sentence retries and checks `ctx.Done()` before every frame.

- [ ] **Step 4: Run tests and verify logit/frame parity against `.scratch/vieneu-app/engine/` reference**

Run: `CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go test -race ./internal/v3turbo -v`
Verify greedy/fixed-seed frame output decoded through `internal/moss` produces clear, natural Vietnamese speech matching `audio.cpp` / `VieNeu-TTS-Rust`.
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add internal/v3turbo
git commit -m "feat(v3turbo): implement pure-Go VieNeu v3-Turbo Qwen3 backbone and acoustic decoder"
```

---

### Task 9: Public Go SDK (`vieneu` root package)

**Files:**
- Create: `types.go`, `chunker.go`, `voices.go`, `engine.go`
- Test: `engine_test.go`

**Interfaces:**
- Consumes: `internal/assets`, `internal/gguf`, `internal/kernels`, `internal/audio`, `internal/g2p`, `internal/speaker`, `internal/moss`, `internal/v3turbo`.
- Produces (public root package `vieneu`):
  - `var ErrAssetMissing = ...` (re-exported / unwrapped via `errors.Is`)
  - `type Options struct { Home, ModelVariant, ModelPath, DictPath, VoicesDir, SpeakerEncoderPath string; Threads int; AutoDownload bool }`
  - `type Request struct { Text, Voice string; CustomVoice *Voice; RefAudioWAV []byte; Speed float64; Seed uint64; Temperature, TopP float32; TopK int }`
  - `type Audio struct { Samples []float32; SampleRate int }` (`WriteWAV(w io.Writer) error`, `PCM16LE() []byte`, `Duration() time.Duration`)
  - `type Chunk struct { Samples []float32; SampleRate int; Index int; Final bool }`
  - `type Voice struct { Name string; RefCodes [][16]int32; SpeakerEmb []float32; Custom bool }`
  - `type VoiceInfo struct { Name string; Custom bool }`
  - `type DownloadOptions struct { Home, ModelVariant string; IncludeSpeakerEncoder bool; Progress func(name string, done, total int64) }`
  - `func Download(ctx context.Context, opts DownloadOptions) error`
  - `type Engine struct{ ... }`
  - `func Open(ctx context.Context, opts Options) (*Engine, error)`
  - `func (e *Engine) Synthesize(ctx context.Context, req Request) (*Audio, error)`
  - `func (e *Engine) SynthesizeStream(ctx context.Context, req Request, onChunk func(Chunk) error) error`
  - `func (e *Engine) CloneVoice(ctx context.Context, wavData []byte) (*Voice, error)`
  - `func (e *Engine) SaveVoice(name string, v *Voice) error`
  - `func (e *Engine) DeleteVoice(name string) error`
  - `func (e *Engine) ListVoices() ([]VoiceInfo, error)`
  - `func (e *Engine) Close() error`

- [ ] **Step 1: Write failing tests in `engine_test.go`**

```go
func TestChunkVietnameseText(t *testing.T) {
	// Splits long paragraphs at sentence/clause boundaries <= 256 chars;
	// turns dot/ellipsis-only lines ("…..") into pause markers rather than spoken chunks.
}

func TestVoiceNameValidationAndSaveLoad(t *testing.T) {
	// Valid names ("my_voice-1") save & reload ref_codes.txt + speaker.emb.txt cleanly.
	// Unsafe names ("../evil", "a/b", "", ".hidden") are rejected with an error.
}

func TestEngineConcurrencyCancellationAndVoiceSwitching(t *testing.T) {
	// Review Focus #4 (runs with local .scratch assets when present, plus mock unit test):
	// 1. Fire 4 concurrent Synthesize/SynthesizeStream calls with alternating voices;
	//    cancel 2 mid-flight via context.WithCancel -> cancelled calls return context.Canceled quickly,
	//    remaining calls complete cleanly with exact voice isolation and zero race conditions.
	// 2. Back-to-back xuan_vinh -> doan_trang -> xuan_vinh with fixed seed produces identical audio
	//    for the two xuan_vinh calls (zero KV-cache/voice bleed).
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go test . -v`
Expected: FAIL

- [ ] **Step 3: Implement `types.go`, `chunker.go`, `voices.go`, and `engine.go`**

- `engine.go`: serialize active inference with a context-aware semaphore (`chan struct{}` of size 1 so queued callers exit immediately on `ctx.Done()` without waiting for the running job!).
- `Synthesize`: chunk text → G2P → `v3turbo.GenerateFrames` (offline w/ retries) → `moss.DecodeFull` → `audio.TimeScale` (bypass if `speed == 1.0`) → `audio.CrossfadeAppend` + pause insertion.
- `SynthesizeStream`: chunk text → G2P → `v3turbo.GenerateFramesStream` feeding `moss.StreamDecoder` every stream window (e.g. 6–8 frames for TTFA ≤ 500 ms) → `audio.StreamTimeScaler` (bypass if `speed == 1.0`) → invoke `onChunk`.
- `CloneVoice`: lazily load `speaker_encoder.onnx` (via `assets.ResolveSpeakerEncoder`, offline unless `AutoDownload`) once via `sync.Mutex`, decode WAV (`audio.ReadWAV`), extract 192-dim CAM++ embedding + MOSS Encoder ref codes (`audio.ResampleSinc` to 48 kHz, ≤ 8 s).
- `SaveVoice`/`DeleteVoice`: enforce strict voice name allowlist `^[a-zA-Z0-9_-]{1,64}$` so voice storage can never escape `CustomVoicesDir`.

- [ ] **Step 4: Run tests under `-race`**

Run: `CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go test -race . -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add types.go chunker.go voices.go engine.go engine_test.go
git commit -m "feat(sdk): add thread-safe pure-Go vieneu Engine SDK with streaming and voice cloning"
```

---

### Task 10: CLI & OpenAI-Compatible 48 kHz HTTP Server (`cmd/vieneu`)

**Files:**
- Create: `cmd/vieneu/main.go`, `cmd/vieneu/server.go`
- Test: `cmd/vieneu/server_test.go`

**Interfaces:**
- Consumes: root package `vieneu`, `internal/audio`.
- Produces:
  - CLI binary `vieneu` with subcommands: `speak`, `stream`, `clone`, `voices`, `download`, `serve`.
  - HTTP handler `newServerHandler(svc ttsService) http.Handler` serving:
    - `POST /v1/audio/speech` (JSON: `model` aliases `tts-1`, `tts-1-hd`, `vieneu-v3-turbo`, `vieneu-v3-turbo-q8`, `vieneu-v3-turbo-bf16`; `input`, `voice`, `response_format` `"wav"`|`"pcm"`, `speed`, optional `seed`, `ref_audio_base64`, `stream`)
    - `POST /v1/voices/clone` (multipart form: `name` + `file` WAV, max 25 MiB)
    - `GET /v1/voices`, `GET /v1/models`, `GET /health`

- [ ] **Step 1: Write failing tests in `cmd/vieneu/server_test.go`**

```go
func TestSpeechEndpointWAVAndStreamingPCM(t *testing.T) {
	// With mock ttsService:
	// 1. POST /v1/audio/speech {model:"tts-1", input:"Xin chào", voice:"xuan_vinh", response_format:"wav"}
	//    -> 200, Content-Type audio/wav, valid 48 kHz RIFF/WAVE header.
	// 2. POST /v1/audio/speech {model:"vieneu-v3-turbo", input:"Xin chào", voice:"xuan_vinh", response_format:"pcm"}
	//    -> 200, Content-Type audio/pcm, streams chunked s16le bytes via SynthesizeStream.
}

func TestHostileAndMalformedHTTPInputs(t *testing.T) {
	// Review Focus #5:
	// 1. stream:true with response_format:"wav" -> 400 Bad Request mentioning "pcm".
	// 2. Unknown voice -> 404 Not Found.
	// 3. Invalid speed (0.2 or 3.0) or empty input -> 400 Bad Request.
	// 4. Oversized request body (> 25 MiB on /v1/audio/speech or /v1/voices/clone) -> 413 Request Entity Too Large;
	//    len(input) > 50000 chars -> 400 Bad Request.
	// 5. POST /v1/voices/clone with name="../evil" -> 400 Bad Request, nothing written.
	// 6. Cancelling client request context mid-PCM stream cancels service ctx immediately.
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `CGO_ENABLED=0 go test ./cmd/vieneu -v`
Expected: FAIL

- [ ] **Step 3: Implement `cmd/vieneu/main.go` and `cmd/vieneu/server.go`**

- `server.go`: define small `ttsService` interface implemented by `*vieneu.Engine` so HTTP tests run fast and deterministically. Use `http.MaxBytesReader` on request bodies, flush `http.Flusher` after each `Chunk` on `response_format="pcm"`, pass `r.Context()` directly into `Synthesize`/`SynthesizeStream`/`CloneVoice`, and gracefully shut down on `SIGINT`/`SIGTERM`.
- `main.go`: clean Go `flag.FlagSet` per subcommand (`speak`, `stream`, `clone`, `voices`, `download`, `serve`) with clear usage text and non-zero exit codes on error.

- [ ] **Step 4: Run tests to verify pass**

Run: `CGO_ENABLED=0 go test -race ./cmd/vieneu -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add cmd/vieneu
git commit -m "feat(cli): add vieneu CLI and OpenAI-compatible 48 kHz HTTP server"
```

---

### Task 11: End-to-End Verification, Performance Benchmarks & Documentation

**Files:**
- Create: `e2e_test.go`
- Modify: `README.md`

**Interfaces:**
- Consumes: root package `vieneu` and `cmd/vieneu`.
- Produces: verified standalone static binary (`CGO_ENABLED=0`), measured RTF/TTFA benchmark suite, and complete v1 `README.md`.

- [ ] **Step 1: Write end-to-end integration & benchmark tests in `e2e_test.go`**

```go
func TestEndToEndSynthesizeStreamAndClone(t *testing.T) {
	// Guarded by local asset availability (.scratch/vieneu-app/engine/ or VIENEU_HOME):
	// 1. Open Engine offline (verify zero network access).
	// 2. Synthesize a multi-sentence Vietnamese + English sentence with xuan_vinh -> valid 48 kHz WAV > 2 s, finite RMS.
	// 3. SynthesizeStream -> measure TTFA (assert <= 500 ms on normal load) and RTF (assert <= 0.70).
	// 4. CloneVoice from a 48 kHz sample WAV -> SaveVoice -> Synthesize with cloned voice -> non-silent valid WAV.
}

func BenchmarkSynthesizeOffline(b *testing.B) // reports ms/op and RTF custom metric
func BenchmarkSynthesizeStream(b *testing.B)  // reports TTFA and streaming RTF custom metrics
```

- [ ] **Step 2: Build standalone binary and verify zero native dependencies**

Run:
```bash
CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go build -o /tmp/vieneu-bin ./cmd/vieneu
file /tmp/vieneu-bin && (ldd /tmp/vieneu-bin 2>&1 || true)
rm -f /tmp/vieneu-bin
```
Expected: statically linked ELF binary (`not a dynamic executable`), zero `.so` dependencies.

- [ ] **Step 3: Run full test suite (both SIMD and scalar builds) + benchmarks**

Run:
```bash
CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go test -race ./...
CGO_ENABLED=0 go test ./...
CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go test -run TestEndToEnd -bench BenchmarkSynthesize -v .
```
Expected: all tests PASS; measure and record real RTF (target ≤ 0.50 offline, ≤ 0.70 streaming) and TTFA (target ≤ 500 ms) alongside `uptime` host load. Also confirm `.scratch/vieneu-app/prototype/doc-truyen/` is completely unmodified.

- [ ] **Step 4: Rewrite `README.md` for `vieneu-tts-go` v1**

Document features, pure-Go build command (`CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go build ./cmd/vieneu`), `vieneu download`, CLI examples (`speak`, `stream`, `clone`, `serve`), Go SDK usage snippet, OpenAI `/v1/audio/speech` curl examples, hardware/CPU-only notes, and Apache-2.0 license.

- [ ] **Step 5: Commit**

```bash
git add e2e_test.go README.md
git commit -m "test(e2e): add end-to-end benchmarks and update README for vieneu-tts-go v1"
```
