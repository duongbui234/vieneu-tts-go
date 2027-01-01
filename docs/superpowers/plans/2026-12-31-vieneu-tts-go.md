# VieNeu-TTS-Go v1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `vieneu-tts-go` v1 — a 100% pure-Go (`CGO_ENABLED=0`) VieNeu-TTS v3-Turbo (48 kHz) inference engine with preset voices, pure-Go zero-shot voice cloning (MOSS Encoder + CAM++), pure-Go Vietnamese `sea-g2p` v0.13.1, Go SDK, CLI, and OpenAI-compatible 48 kHz HTTP server.

**Architecture:** Clean layered pure-Go module with zero C/C++/Rust runtime dependencies. Low-level `internal/*` packages isolate GGUF loading, Go 1.27.5 `simd/archsimd` (AMD64 AVX2+FMA and ARM64 NEON + non-silent scalar fallback) kernels, audio DSP, MOSS-Audio-Tokenizer-Nano (offline + stateful streaming KV-cache decoder & encoder), Qwen3 + 1-layer Acoustic v3-Turbo generator + GGUF BPE tokenizer, `SEAP` v1/v2 Vietnamese `sea-g2p` v0.13.1, and CAM++ ONNX-weight execution; the root `vieneu` package exposes a thread-safe serialized SDK consumed by `cmd/vieneu` (CLI + `net/http` server). Tasks are ordered to prove real speech quality, logit parity, and full-pipeline RTF/TTFA from pre-phonemized input at Task 6 before porting G2P, voice cloning, and the HTTP server.

**Tech Stack:** Go `1.27.5` (`CGO_ENABLED=0` for production builds & pure-Go tests; `CGO_ENABLED=1` solely for Go's `-race` detector in tests; `GOAMD64=v3 GOEXPERIMENT=simd` on AMD64, `GOEXPERIMENT=simd` on ARM64, non-silent scalar fallback elsewhere), Go standard library only (zero third-party runtime dependencies).

**Spec:** `docs/superpowers/specs/2026-12-31-vieneu-tts-go-design.md`

## Global Constraints

- `go 1.27.5`, **zero** `import "C"` (`CGO_ENABLED=1 go list -f '{{if .CgoFiles}}{{.ImportPath}}{{end}}' ./...` must print nothing; with `CGO_ENABLED=0` Go hides cgo files, so that form of the check always passes), **zero** `purego`/`.so`/`.dylib`/`.dll` loading, **zero** subprocess calls to Python/Rust/ONNX Runtime/ffmpeg at runtime.
- **Test & build commands (do not mix `CGO_ENABLED=0` with `-race`):**
  - Pure-Go SIMD tests & production builds (AMD64): `CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go test|build ./...`
  - Pure-Go SIMD builds (ARM64 / Apple Silicon): `CGO_ENABLED=0 GOEXPERIMENT=simd go test|build ./...` (cross-compile verified via `GOOS=darwin GOARCH=arm64 CGO_ENABLED=0 GOEXPERIMENT=simd go build ./...`)
  - Pure-Go scalar tests: `CGO_ENABLED=0 go test ./...`
  - Race detector tests (Linux `-race` requires cgo for Go's race runtime only): `CGO_ENABLED=1 GOAMD64=v3 GOEXPERIMENT=simd go test -race ./...`
- Never mix scalar Go `float32` math inside `simd/archsimd` AVX2 hot loops (avoids Intel AVX-SSE transition stalls); hot GEMV/attention loops must report `0 allocs/op`.
- Scalar float loops anywhere else in the module: write `float64(a*b) + c` (or `float32(a*b) + c`) so that Go does not fuse the multiply-add. With `GOAMD64=v3 GOEXPERIMENT=simd` on Go 1.27.5, a loop that mixes fused and ordinary scalar instructions can run about 50x slower once its goroutine has been preempted (measured on the 30 s fbank on a cloud Xeon: 21 ms -> 1.1 s; back to 21 ms with `GODEBUG=asyncpreemptoff=1` or without fusing). Benchmark such loops in the SIMD build, not only in the scalar one.
- Non-silent scalar guardrail: builds without `GOEXPERIMENT=simd` expose `SIMDEnabled() == false`, warn visibly on SDK `Open` and CLI startup with the exact rebuild command (unless `AllowScalar: true`), and fail fast when `Options.RequireSIMD == true` (`ErrSIMDRequired`).
- Performance targets on normal-load i7-12700H (`GOAMD64=v3 GOEXPERIMENT=simd`): full-utterance `RTF ≤ 0.50`; intra-sentence streaming `TTFA ≤ 500 ms` and `RTF ≤ 0.70`.
- Offline by default at runtime: `Open`, `Synthesize`, `SynthesizeStream`, `CloneVoice`, `vieneu speak`, `vieneu stream`, `vieneu serve` never make outbound network calls unless `Options.AutoDownload == true`; missing files return typed `ErrAssetMissing`.
- Pinned upstream artifacts (never committed to git): HF `pnnbao-ump/VieNeu-TTS-v3-Turbo` commit `b5daee790bf7f94da74232259b4d8388dd2b80a7` (`gguf/vieneu-v3-turbo-q8_0.gguf` SHA-256 `a60569e5d7dd6f24cbb7bb2e7c472bb988ad19563a4e78f0cc67cc53fd189bb4`, `gguf/vieneu-v3-turbo-bf16.gguf`, 25 preset voices under `gguf/voices/`, `speaker_encoder.onnx` 28,303,423 bytes) and GitHub **`pnnbao97/sea-g2p` release `v0.13.1`** (`sea_g2p.bin` SHA-256 `4346e690d0711ebc5231e7a42c5c88aaf6e40377e894b4617c018fd81c6f4096`).
- `.scratch/vieneu-app/prototype/doc-truyen/` and `.scratch/vieneu-app/engine/` must remain completely untouched (used read-only as offline test oracles when present locally); add `/.scratch/` to `.gitignore`.
- Repository license remains Apache-2.0 (`LICENSE`, `NOTICE` attributes VieNeu-TTS, MOSS-Audio-Tokenizer-Nano, `sea-g2p`, 3D-Speaker CAM++, and `VieNeu-TTS-Rust`).

## Review Focus

1. **Corrupted/truncated cached asset or interrupted download** — SHA-256 mismatch or partial file must return a descriptive error and never overwrite a valid cached file or leave a partial file at the target path (pinned in Task 1).
2. **Degenerate or unusual reference WAV & speed inputs** — non-48 kHz stereo/32-bit float WAVs, leading/trailing silence, ultra-short (< 50 ms) or all-silent WAVs, and speed outside `[0.5, 2.0]` must return clean errors or finite trimmed audio with zero NaN/Inf/panic (pinned in Task 4).
3. **Pathological Vietnamese/mixed text & Unicode regex boundaries** — empty/whitespace text, ellipsis/punctuation-only lines (`"…..."`), emojis/CJK/control characters, Vietnamese accented word boundaries (`"độ ẩm 80"`, `"âm âm 5"`), `"Đi đâu thế?"`, unknown `[bracket]` tags, or unclosed `<en>` tags must not panic, mis-match ASCII `\b`, or emit out-of-range token IDs (pinned in Task 7).
4. **Concurrent requests, rapid mid-frame cancellation & back-to-back voice switching** — cancelling queued or running requests via `ctx` and switching voices across consecutive calls must leave KV-caches clean, never leak voice state across calls, and pass `CGO_ENABLED=1 go test -race` (pinned in Task 9).
5. **Hostile or malformed HTTP/CLI inputs** — path traversal in cloned voice names (`../evil`), `stream: true` with `response_format: "wav"`, unknown voices, oversized payloads, and client disconnects mid-stream must fail with `400`/`404`/`413` and never write outside the voices directory (pinned in Task 10).

## File Structure

- `go.mod` / `go.sum` — clean pure-Go `go 1.27.5` module (remove `onnxruntime_go`, `moc0/`, `.github/workflows/moc0.yml`, `.github/workflows/nghe-mu.yml`).
- `.github/workflows/ci.yml` — GitHub Actions CI running pure-Go SIMD, scalar, and `-race` tests on `ubuntu-latest` (Linux x64), `ubuntu-24.04-arm` (Linux ARM64), and `macos-latest` (Apple Silicon ARM64).
- `.gitignore` — add `/.scratch/`.
- `Makefile` — convenience `build`, `test`, `test-race`, `bench` targets with `GOAMD64=v3 GOEXPERIMENT=simd` (AMD64) / `GOEXPERIMENT=simd` (ARM64).
- `NOTICE` / `README.md` — upstream attributions and v1 build/usage documentation.
- `internal/assets/`
  - `manifest.go` — pinned HF/GitHub URLs, 25 preset voice IDs, hardcoded SHA-256 manifest.
  - `cache.go` — offline path resolution (`VIENEU_HOME` / XDG cache / overrides), `ErrAssetMissing`, SHA-256 verification.
  - `download.go` — lockfile-guarded HTTP downloader with SHA-256 verification and atomic rename.
- `internal/gguf/`
  - `gguf.go` — GGUF v2/v3 parser (`audiocpp.tensor_names`/`ranks`/`shapes`, `audiocpp.embedded_files.*`).
  - `types.go` — `Q8Matrix` (aligned f32 scales + `[32]int8` blocks), `F32Matrix`, `F16`/`BF16` decoders.
- `internal/kernels/`
  - `kernels.go` — exported entry points shared by every backend.
  - `pool.go` — race-free bounded-spin goroutine pool (`SpinPool`).
  - `kernels_simd_amd64.go` (`//go:build goexperiment.simd && amd64.v3`) — AVX2+FMA `Float32x8`/`Int8x32` kernels (`SIMDEnabled() == true`, `KernelBackend() == "amd64-avx2-archsimd"`).
  - `kernels_simd_arm64.go` (`//go:build goexperiment.simd && arm64`) — NEON `Float32x4`/`Int8x16` kernels (`SIMDEnabled() == true`, `KernelBackend() == "arm64-neon-archsimd"`).
  - `kernels_scalar.go` (`//go:build !(goexperiment.simd && (amd64.v3 || arm64))`) — portable pure-Go scalar fallback (`SIMDEnabled() == false`, `KernelBackend() == "scalar"`).
  - `conv.go` — `Conv1D`, `Conv2D`, `BatchNorm1D`, `BatchNorm2D` (used by CAM++); `AvgPool1D` is added in Task 8.
- `internal/audio/`
  - `wav.go` — pure-Go WAV reader/writer (16-bit PCM & 32-bit float, mono/stereo mixdown) and `s16le` PCM encoding.
  - `resample.go` — pure-Go Kaiser-windowed sinc resampler with the band edges of soxr's HQ setting, which upstream uses (not the kernel of `VieNeu-TTS-Rust`'s `resample_sinc_mono`).
  - `trim.go` — leading/trailing silence trimming (`TrimSilence`) and valley-cut reference trimmer ≤ 8 s (`TrimRefAudio`).
  - `fbank.go` — pure-Go radix-2 FFT + 80-bin Kaldi log-mel filterbank (16 kHz, Povey window, per-bin mean norm).
  - `wsola.go` — pure-Go pitch-preserving speed scaling (`0.5×–2.0×`): full-buffer `TimeScale` + stateful `StreamTimeScaler`, plus the chunk crossfade helper (pauses are inserted by `engine.go` in Task 9).
- `internal/moss/`
  - `config.go` — parser for embedded `speech_tokenizer/config.json`.
  - `rlfq.go` — weight-norm (`W = g * v / ||v||_2`) RLFQ quantizer & dequantizer (16 codebooks).
  - `transformer.go` — Patch/Unpatch + Causal Transformer stages (RoPE, LayerNorm, GELU, LayerScale, sliding causal KV-cache).
  - `codec.go` — `Codec` (`DecodeFull`, `NewStreamDecoder`, `Encode`).
- `internal/v3turbo/`
  - `config.go` — parser for embedded `config.json`.
  - `tokenizer.go` — pure-Go ByteLevel BPE tokenizer loading embedded `tokenizer.json`.
  - `backbone.go` — 12-layer Qwen3 GQA backbone + `xvec_proj` (Linear 192→768 + LayerNorm 768) + pre-allocated KV-cache.
  - `acoustic.go` — 1-layer local acoustic decoder (`slot_pos_emb [17,768]`, 16 RVQ slots, local KV-cache).
  - `sampler.go` — temperature, top-k, top-p, sliding-window repetition penalty, deterministic RNG.
  - `model.go` — prompt assembly, `Logits` / `GenerateFrames` (offline w/ retries) & `GenerateFramesStream` (intra-sentence, `ctx.Done()` per frame).
- `internal/g2p/`
  - `seap.go` — pure-Go `SEAP` v1/v2 binary dictionary reader (`sea_g2p.bin`).
  - `reutil.go` — Unicode word-boundary matcher & left-to-right lookaround rule scanner compensating for Go RE2's ASCII-only `\b` and lack of lookarounds.
  - `vi_normalize.go`, `vi_num.go`, `vi_math.go`, `vi_datetime.go`, `vi_units.go`, `vi_misc.go`, `vi_technical.go`, `vi_tables.go` — pure-Go port exclusively from upstream `pnnbao97/sea-g2p` `v0.13.1` (+ embedded bigram/syllable/brands/English-top-word tables).
  - `g2p.go` — mixed Vi–En phoneme converter (`propagate_language`, `segment_oov`, `punc.rs` rules, inline emotion tags).
- `internal/speaker/`
  - `onnx_weights.go` — minimal pure-Go ONNX `ModelProto`/`TensorProto` initializer extractor (reads `speaker_encoder.onnx` directly).
  - `campplus.go` — pure-Go CAM++ (`CAMPPlus`) 2D FCM + 3 dense TDNN CAM blocks + StatsPool → 192-dim speaker embedding.
- Root package `vieneu` (`github.com/duongbui234/vieneu-tts-go`):
  - `types.go` — public `Options`, `Request`, `Audio`, `Chunk`, `Voice`, `VoiceInfo`, `DownloadOptions`, `ErrAssetMissing`, `ErrSIMDRequired`, `ErrInvalidInput`, `SIMDEnabled()`, `KernelBackend()`.
  - `chunker.go` — Vietnamese sentence/clause text chunker (~256 chars, as VieNeu-TTS 3.9.2 cuts) and ellipsis/pause handling.
  - `join.go` — leading-silence trimming, pauses and fades between chunks, the same for a whole text and for a stream.
  - `voices.go` — preset + custom saved voice loader/saver/validator (`ref_codes.txt` + `speaker.emb.txt`).
  - `engine.go` — `Open`, `Download`, `Engine` serialized queue, `Synthesize`, `SynthesizeStream`, `CloneVoice`, `Close`.
- `cmd/vieneu/`
  - `main.go` — CLI dispatcher, help texts, flags that the commands share, exit codes.
  - `speak.go` (`speak`, `stream`), `voices.go` (`voices`, `clone`), `download.go`, `serve.go` (listening and shutdown) — the commands. The engine warns of scalar builds.
  - `server.go` — `net/http` OpenAI-compatible 48 kHz server (`/v1/audio/speech`, `/v1/voices/clone`, `/v1/voices`, `/v1/models`, `/health`).

---

### Task 1: Repository Cleanup, CI Workflow, Build Makefile & Asset Manifest / Offline Cache (`internal/assets`)

**Files:**
- Delete: `moc0/` (entire directory), `.github/workflows/moc0.yml`, `.github/workflows/nghe-mu.yml`
- Modify: `go.mod`, `go.sum`, `.gitignore`, `NOTICE`, `README.md` (only the parts that describe `moc0/`)
- Create: `.github/workflows/ci.yml`, `Makefile`, `internal/assets/manifest.go`, `internal/assets/cache.go`, `internal/assets/download.go`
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

- [ ] **Step 1: Remove `moc0/` + its workflows, add `.github/workflows/ci.yml`, update `.gitignore`, `go.mod`, `NOTICE`, and add `Makefile`**

Remove `moc0/`, `.github/workflows/moc0.yml`, and `.github/workflows/nghe-mu.yml`. Add `/.scratch/` to `.gitignore`. Drop `github.com/yalue/onnxruntime_go` from `go.mod` so `go.mod` contains only `module github.com/duongbui234/vieneu-tts-go` and `go 1.27.5`. Add upstream Apache-2.0 / attribution entries in `NOTICE` for VieNeu-TTS, MOSS-Audio-Tokenizer-Nano, `sea-g2p`, 3D-Speaker CAM++, and `VieNeu-TTS-Rust`. Add `Makefile` with `build`, `test`, `test-scalar`, `test-race`, `bench`, and `build-arm64` targets setting `GOAMD64=v3 GOEXPERIMENT=simd` on AMD64 and `GOEXPERIMENT=simd` on ARM64. Add `.github/workflows/ci.yml` triggered on `push` to `main` and `pull_request`, running on matrix `[ubuntu-latest, ubuntu-24.04-arm, macos-latest]` (all free on public GitHub repos; Go version from `go.mod`):
- Verify zero `CgoFiles` across `./...` (run `go list` with `CGO_ENABLED=1`, see Global Constraints).
- On `ubuntu-latest` (x64): run `CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go test ./...`, `CGO_ENABLED=0 go test ./...`, and `CGO_ENABLED=1 GOAMD64=v3 GOEXPERIMENT=simd go test -race ./...`. (The `./internal/kernels` scalar-fallback line is added in Task 3, when that package exists.)
- On `ubuntu-24.04-arm` and `macos-latest` (ARM64): run `CGO_ENABLED=0 GOEXPERIMENT=simd go test ./...`, `CGO_ENABLED=0 go test ./...`, and `CGO_ENABLED=1 GOEXPERIMENT=simd go test -race ./...`.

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

Pin HF commit `b5daee790bf7f94da74232259b4d8388dd2b80a7` (`vieneu-v3-turbo-q8_0.gguf` SHA-256 `a60569e5d7dd6f24cbb7bb2e7c472bb988ad19563a4e78f0cc67cc53fd189bb4`, `vieneu-v3-turbo-bf16.gguf`, `speaker_encoder.onnx`, and all 25 preset voice IDs from `gguf/voices/` — populate the remaining pinned SHA-256s from HF commit `b5daee790bf7f94da74232259b4d8388dd2b80a7`: `lfs.oid` for the LFS files; the voice `.txt` files are plain git files with no `lfs.oid`, so hash the downloaded bytes after checking them against the tree's git blob id) plus `https://github.com/pnnbao97/sea-g2p/releases/download/v0.13.1/sea_g2p.bin` (SHA-256 `4346e690d0711ebc5231e7a42c5c88aaf6e40377e894b4617c018fd81c6f4096`). Download to `<target>.tmp.<pid>` under an exclusive lock file, stream-hash SHA-256 while writing, reject mismatch and remove temp file before atomic `os.Rename`.

- [ ] **Step 5: Run pure-Go and race tests**

Run: `CGO_ENABLED=0 go test ./internal/assets -v && CGO_ENABLED=1 go test -race ./internal/assets -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add -A moc0 .github/workflows/moc0.yml .github/workflows/nghe-mu.yml .github/workflows/ci.yml .gitignore go.mod go.sum NOTICE README.md Makefile internal/assets
git commit -m "feat(assets): replace moc0 workflows with cross-platform CI, add Makefile and offline asset cache"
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
  - `type Q8Matrix struct { Rows, Cols, Blocks int; Scales []float32; Qs [][32]int8 }` (`Blocks` = blocks per row = `Cols/32`; block `b` of row `r` is at `r*Blocks+b`)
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

- [ ] **Step 4: Run pure-Go and race tests**

Run: `CGO_ENABLED=0 go test ./internal/gguf -v && CGO_ENABLED=1 go test -race ./internal/gguf -v`
Expected: PASS (including `TestLoadLocalQ8GGUFIfPresent` on this machine)

- [ ] **Step 5: Commit**

```bash
git add internal/gguf
git commit -m "feat(gguf): add pure-Go GGUF v2/v3 parser and Q8_0/F16/BF16 tensor decoders"
```

---

### Task 3: Pure-Go Compute Kernels (AMD64 + ARM64 SIMD + Scalar) & Worker Pool (`internal/kernels`)

**Files:**
- Create: `internal/kernels/kernels.go`, `internal/kernels/pool.go`, `internal/kernels/kernels_simd_amd64.go`, `internal/kernels/kernels_simd_arm64.go`, `internal/kernels/kernels_scalar.go`, `internal/kernels/conv.go`
- Modify: `.github/workflows/ci.yml`
- Test: `internal/kernels/kernels_test.go`

**Interfaces:**
- Consumes: `internal/gguf` (`*gguf.Q8Matrix`, `*gguf.F32Matrix`).
- Produces:
  - `func SIMDEnabled() bool` (`true` on `amd64`/`arm64` with `GOEXPERIMENT=simd`, `false` on scalar fallback)
  - `func KernelBackend() string` (`"amd64-avx2-archsimd"`, `"arm64-neon-archsimd"`, or `"scalar"`)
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
  - `func SoftmaxInPlace(x []float32)` (uses vectorized fast-exp in SIMD builds)
  - `func SiLUMulInPlace(gate, up []float32)` (SwiGLU `silu(gate) * up`)
  - `func GELUInPlace(x []float32)` (exact erf, matching MOSS's PyTorch `nn.GELU()` default)
  - `func CausalAttnHead(q, kBuf, vBuf, out, scores []float32, kStart, kEnd, headDim int, scale float32)`
  - `func Conv1D(p *Pool, in []float32, inC, inT int, w, bias []float32, outC, kSize, stride, pad, dilation, groups int, out []float32)`
  - `func Conv2D(p *Pool, in []float32, inC, inH, inW int, w, bias []float32, outC, kH, kW, sH, sW, pH, pW int, out []float32)`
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

- [ ] **Step 3: Implement `kernels.go`, `pool.go`, `kernels_simd_amd64.go`, `kernels_simd_arm64.go`, `kernels_scalar.go`, and `conv.go`**

- `kernels_simd_amd64.go` (`//go:build goexperiment.simd && amd64.v3`): strictly zero scalar `float32` arithmetic inside AVX2 vector loops (`MatVecQ8F32` 2-row unrolled int8 straight to int32 `Int8x16.ExtendLo8ToInt32 -> Float32x8.MulAdd`, register-tiled `MatMulF32Transpose`, vectorized `Float32x8` degree-5 polynomial `FastExp` for `Softmax`/`SiLU`/`GELU`, `Dot`/`Axpy` AVX2). Using `amd64.v3` ensures building with `GOEXPERIMENT=simd` alone (default `GOAMD64=v1`) does NOT silently select AVX2 with scalar SSE stalls. `archsimd.LoadFloat32x8Part` in Go 1.27.5 reads past the slice, so tails are copied to a buffer.
- `kernels_simd_arm64.go` (`//go:build goexperiment.simd && arm64`): NEON `Float32x4`/`Int8x16` (`ExtendLo8ToInt16`, `HiToLo`, `ExtendLo4ToInt32`, `Float32x4.MulAdd`) implementations with identical exported signatures and math (covers macOS Apple Silicon & Linux ARM64).
- `kernels_scalar.go` (`//go:build !(goexperiment.simd && (amd64.v3 || arm64))`): exact portable scalar fallback reporting `SIMDEnabled() == false`, `KernelBackend() == "scalar"`.
- `kernels.go`: build-tag-free exported entry points (shape checks, row partitioning, math shared by every backend) so the three backends only hold their own primitives.
- `.github/workflows/ci.yml`: on `ubuntu-latest` add `CGO_ENABLED=0 GOEXPERIMENT=simd go test ./internal/kernels` (verifies fallback to scalar without `v3`).
- `pool.go`: atomic generation counter + bounded hot spin (100,000 polls, about 30 to 50 µs, to be retuned on the i7-12700H in Task 6) + `sync.Cond` park when idle (`waiters` atomic avoids missed wakeups and keeps hot path lock-free).

- [ ] **Step 4: Run SIMD, `GOEXPERIMENT=simd` without `v3` fallback, scalar, race, and ARM64 cross-compile checks**

Run:
```bash
CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go test ./internal/kernels -v
CGO_ENABLED=1 GOAMD64=v3 GOEXPERIMENT=simd go test -race ./internal/kernels -v
CGO_ENABLED=0 go test ./internal/kernels -v
CGO_ENABLED=0 GOEXPERIMENT=simd go test ./internal/kernels -v   # must report KernelBackend()=="scalar" / SIMDEnabled()==false without GOAMD64=v3
GOOS=darwin GOARCH=arm64 CGO_ENABLED=0 GOEXPERIMENT=simd go build ./internal/kernels
GOOS=linux GOARCH=arm64 CGO_ENABLED=0 GOEXPERIMENT=simd go build ./internal/kernels
```
Expected: PASS on all 6 commands, `0 allocs/op` confirmed, and `GOEXPERIMENT=simd` without `GOAMD64=v3` cleanly selects `"scalar"`.

- [ ] **Step 5: Commit**

```bash
git add internal/kernels .github/workflows/ci.yml
git commit -m "feat(kernels): add Go 1.27 archsimd AMD64+ARM64 kernels, scalar fallback, and SpinPool"
```

---

### Task 4: Pure-Go Audio DSP (`internal/audio`)

**Files:**
- Create: `internal/audio/wav.go`, `internal/audio/resample.go`, `internal/audio/trim.go`, `internal/audio/fbank.go`, `internal/audio/wsola.go`
- Create: `internal/audio/testdata/` (small reference outputs of `VieNeu-TTS-Rust`, raw binary, no `.wav`: `.gitignore` blocks it)
- Modify: `NOTICE` (which files are ported from `VieNeu-TTS-Rust`)
- Test: `internal/audio/audio_test.go`

**Interfaces:**
- Consumes: Go standard library.
- Produces:
  - `func ReadWAV(r io.Reader) (samples []float32, sampleRate int, err error)` (supports 16-bit PCM & 32-bit IEEE float, mono/stereo mixdown to mono `[-1, 1]`)
  - `func WriteWAV16(w io.Writer, samples []float32, sampleRate int) error`
  - `func EncodePCM16LE(dst []byte, samples []float32) []byte`
  - `func ResampleSinc(in []float32, srcRate, dstRate int) []float32`
  - `func TrimSilence(samples []float32, sampleRate int) []float32` (removes leading/trailing silence below -45 dBFS keeping a 10 ms safety margin)
  - `func TrimRefAudio(samples []float32, sampleRate int, maxSec float64) []float32` (calls `TrimSilence`, then if longer than `maxSec` [8.0 s], cuts at the lowest-RMS speech valley between 3.2 s and `maxSec`)
  - `func KaldiFbank80(wav16k []float32) (frames int, feats []float32, err error)` (16 kHz, 25 ms/10 ms, pre-emphasis 0.97, Povey window, 20–8000 Hz, 80 mel bins, per-bin mean subtraction)
  - `func TimeScale(samples []float32, sampleRate int, speed float64) ([]float32, error)` (`speed` in `[0.5, 2.0]`, identity copy at `1.0`)
  - `type StreamTimeScaler struct{ ... }` (`NewStreamTimeScaler(sampleRate int, speed float64) (*StreamTimeScaler, error)`, `Push(chunk []float32) []float32`, `Flush() []float32`)
  - `func CrossfadeAppend(dst, next []float32, fadeSamples int) []float32`

- [ ] **Step 1: Write failing tests in `internal/audio/audio_test.go`**

```go
func TestWAVRoundTripMonoStereoAndFloat32(t *testing.T) {
	// Round-trip 48 kHz mono PCM16, decode 8 kHz stereo float32 WAV -> mono average, reject truncated header.
}

func TestTrimSilenceAndTrimRefAudio(t *testing.T) {
	// 1. 0.5s silence + 2.0s tone + 0.5s silence -> TrimSilence strips both edges leaving ~2.02s.
	// 2. 12s audio with a quiet valley at 6.0s -> TrimRefAudio(maxSec=8.0) cuts near 6.0s (<= 8.0s).
	// 3. All-zero silence -> TrimSilence returns finite non-panicking slice without crashing.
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

- [ ] **Step 3: Implement `wav.go`, `resample.go`, `trim.go`, `fbank.go`, and `wsola.go`**

Match `VieNeu-TTS-Rust`'s `ort_runtime.rs` (`kaldi_fbank` with Povey window `pow(0.5 - 0.5*cos(2πn/(N-1)), 0.85)`, frame length 400, shift 160, FFT size 512, pre-emphasis 0.97, DC removal, mel 20–8000 Hz, log energy floor `1.1920929e-07` (float32 epsilon, as in `torchaudio`), per-mel-bin mean norm), `engine.rs` (`resample_sinc_mono`; `edge_silence` / `trim_long_reference_at_valley` for leading/trailing silence trim + valley cut ≤ 8 s), and `wsola.rs` (monotonic forward-cursor TD-PICOLA / WSOLA pitch-period overlap-add, supporting both batch and streaming chunk push/flush).

- [ ] **Step 4: Run pure-Go and race tests**

Run: `CGO_ENABLED=0 go test ./internal/audio -v && CGO_ENABLED=1 go test -race ./internal/audio -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add internal/audio NOTICE
git commit -m "feat(audio): add pure-Go WAV, sinc resampler, silence trimmer, Kaldi fbank, and streaming WSOLA"
```

---

### Task 5: Pure-Go MOSS-Audio-Tokenizer-Nano Codec (`internal/moss`)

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
- Implement `StreamDecoder` maintaining a sliding causal KV-cache per layer of each of the 4 stages, bounded to `context_duration * stageHz` tokens: a linear window that is compacted when full (`CausalAttnHead` takes one contiguous `[kStart, kEnd)`).
- Implement `Encoder` (mono→2ch interleave → symmetric 4 encoder stages `encoder.0..8` → `input_proj` → greedy residual L2-nearest quantization across 16 codebooks).

- [ ] **Step 4: Run SIMD, scalar, race tests and verify waveform parity against reference MOSS decode**

Run:
```bash
CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go test ./internal/moss -v
CGO_ENABLED=1 GOAMD64=v3 GOEXPERIMENT=simd go test -race ./internal/moss -v
```
Verify decoded waveform from `voices/xuan_vinh/ref_codes.txt` matches `VieNeu-TTS-Rust` / `audio.cpp` decoded waveform (cosine ≥ 0.999) and benchmark 25-frame decode latency.
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add internal/moss
git commit -m "feat(moss): implement pure-Go MOSS-Audio-Tokenizer-Nano offline/streaming decoder and encoder"
```

---

### Task 6: Pure-Go GGUF BPE Tokenizer, VieNeu v3-Turbo Model & Early End-to-End Speech + Speed Gate (`internal/v3turbo`)

**Files:**
- Create: `internal/v3turbo/config.go`, `internal/v3turbo/tokenizer.go`, `internal/v3turbo/backbone.go`, `internal/v3turbo/acoustic.go`, `internal/v3turbo/sampler.go`, `internal/v3turbo/model.go`
- Modify: `internal/kernels/kernels.go`, `internal/kernels/kernels_simd_amd64.go`, `internal/kernels/kernels_simd_arm64.go`, `internal/kernels/kernels_scalar.go` (add `MatMulQ8F32Transpose`)
- Test: `internal/v3turbo/v3turbo_test.go`, `internal/kernels/kernels_test.go`

**Interfaces:**
- Consumes: `internal/gguf` (`*gguf.File`), `internal/kernels` (`Pool`, `MatVecQ8F32`, `MatVecF32`, `MatMulF32Transpose`, `RMSNorm`, `LayerNorm`, `ApplyRoPEHalfSplit`, `SiLUMulInPlace`, `SoftmaxInPlace`, `CausalAttnHead`), `internal/moss` (in integration test/benchmark), `internal/audio` (in integration test).
- Produces:
  - In `internal/kernels`: `func MatMulQ8F32Transpose(p *Pool, x []float32, M int, w *gguf.Q8Matrix, y []float32)` (`Y[M,Rows] = X[M,Cols] * W[Rows,Cols]^T` with Q8_0 weights; same layout as `MatMulF32Transpose`, `y` must not overlap `x`, 0 allocs). It loads and widens each weight block once for several tokens, which one `MatVecQ8F32` per token cannot do. Used for prompt prefill.
  - `type Tokenizer struct{ ... }` (`LoadTokenizer(tokenizerJSON []byte) (*Tokenizer, error)`, `(t *Tokenizer) Encode(text string) []int32`, `(t *Tokenizer) TokenID(tok string) (int32, bool)`, `(t *Tokenizer) VocabSize() int`)
  - `type GenerateOptions struct { Temperature, TopP, RepetitionPenalty float32; TopK, RepWindow, MaxFrames int; Seed uint64; EmotionID int32; StyleID int32 }`
  - `type Prompt struct { TextTokens []int32; RefCodes [][16]int32; SpeakerEmb []float32 }`
  - `type Model struct{ ... }`
  - `func Load(g *gguf.File, pool *kernels.Pool) (*Model, error)`
  - `func (m *Model) Tokenizer() *Tokenizer`
  - `func (m *Model) PrefillAndFirstLogits(p Prompt, opts GenerateOptions) (semanticLogits []float32, acousticSlot0Logits []float32, err error)` (used by logit parity test)
  - `func (m *Model) GenerateFrames(ctx context.Context, p Prompt, opts GenerateOptions) ([][16]int32, error)` (offline mode with short-clip & max-length retry safeguards)
  - `func (m *Model) GenerateFramesStream(ctx context.Context, p Prompt, opts GenerateOptions, onFrame func(frame [16]int32) error) error` (intra-sentence streaming mode without mid-sentence retries; checks `ctx.Done()` every frame)

- [ ] **Step 1: Write failing tests in `internal/v3turbo/v3turbo_test.go`**

```go
// internal/kernels/kernels_test.go
func TestMatMulQ8F32Transpose(t *testing.T) {
	// M = 1, 2, 3, 4, 5, 64 and odd row counts against the float64 reference (maxAbs < 1e-5) and against
	// M separate MatVecQ8F32 calls; identical bits for every thread count; 0 allocs; stays in bounds
	// (add it to the parity, thread-count, zero-alloc, guard-page and shape-panic tests from Task 3).
}

func BenchmarkMatMulQ8F32Transpose(b *testing.B) {
	// 3072x768, 768x3072 and 768x768 with M=64, 1 and 4 threads, next to M calls of MatVecQ8F32.
	// Target: about the speed of MatMulF32Transpose, so that 200 tokens through the 105M backbone weights take
	// about 0.3 s on 4 threads (measured on a cloud Xeon: MatMulF32Transpose 0.26 s, MatVecQ8F32 1.2 s).
}
```

```go
// internal/v3turbo/v3turbo_test.go
func TestPrefillMatchesTokenByToken(t *testing.T) {
	// On a tiny synthetic model: prefilling a prompt in batches gives the same last hidden state and KV-cache
	// as feeding the tokens one at a time (maxAbs < 1e-4), for prompt lengths around the batch size
	// (1, 63, 64, 65, 130).
}

func TestTokenizerMatchesEmbeddedGGUF(t *testing.T) {
	// If .scratch/vieneu-app/engine/q8.gguf exists: load embedded tokenizer.json (419 vocab, 119 merges);
	// assert special tokens (<|bos|>=1, <|emotion_0|>=8) and Vietnamese IPA phoneme strings encode deterministically
	// with every token ID in [0, VocabSize).
}

func TestSamplerDeterminismAndConstraints(t *testing.T) {
	// Temperature=0 -> argmax; fixed seed -> identical sequence; top-k=1 -> argmax;
	// repetition penalty reduces probability of tokens inside RepWindow.
}

func TestLogitParityAndEarlySpeechSpeedGate(t *testing.T) {
	// If .scratch/vieneu-app/engine/q8.gguf & voices/xuan_vinh/ exist:
	// 1. Logit parity (Spec §6): compare PrefillAndFirstLogits (semantic + acoustic slot-0 logits)
	//    and greedy (Temperature=0) RVQ frames against reference values from the same q8.gguf prompt
	//    -> cosine >= 0.9999 on logits and greedy frame match.
	// 2. Cancellation: GenerateFramesStream cancelled after 3 frames returns context.Canceled in < 100 ms;
	//    subsequent call produces bit-identical frames (no stale KV-cache bleed).
	// 3. Early end-to-end milestone: feed a pre-phonemized Vietnamese sentence + xuan_vinh ref voice
	//    through v3turbo + moss (both offline DecodeFull and intra-sentence StreamDecoder),
	//    write a valid 48 kHz WAV in t.TempDir(), and log real offline RTF, streaming TTFA, and streaming RTF
	//    BEFORE proceeding to G2P, CAM++, or HTTP server.
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go test ./internal/v3turbo -v`
Expected: FAIL

- [ ] **Step 3: Implement `config.go`, `tokenizer.go`, `backbone.go`, `acoustic.go`, `sampler.go`, and `model.go`**

- `tokenizer.go`: parse `tokenizer.json` embedded inside GGUF (`model.vocab`, `model.merges`, `added_tokens`), implement exact GPT-2/Qwen ByteLevel mapping + pretokenizer split loop (handling `\s+(?!\S)` in Go without RE2 lookahead) + BPE greedy merge rank pass.
- Parse embedded `config.json` dynamically (`hidden_size=768`, `num_hidden_layers=12`, `num_attention_heads=12`, `num_key_value_heads=4`, `head_dim=64`, `local_num_hidden_layers=1`, `local_num_attention_heads=8`, `n_vq=16`, `audio_vocab_size=1024`, special token IDs `0..25`).
- `xvec_proj`: `Linear(192→768)` (`xvec_proj.0`) followed by `LayerNorm(768)` (`xvec_proj.1`).
- `backbone.go`: pre-allocated KV-cache `[12][4][maxPos][64]` (`CausalAttnHead` needs one head's positions contiguous), per-head QK-RMSNorm, half-split RoPE, SwiGLU MLP, `MatVecQ8F32` (for Q8_0 GGUF) or `MatVecF32` (for BF16 GGUF) per generated frame.
- Prompt prefill runs batched, not token by token: up to 64 positions at a time go through each layer with `MatMulQ8F32Transpose` (Q8_0) or `MatMulF32Transpose` (BF16), attention per position and head with `CausalAttnHead` over `[0, pos+1)`, with `ctx.Done()` checked between batches and scratch buffers allocated once. Only the last position needs logits. Reason: one token costs about 6 ms of Q8 linear work (4 threads, cloud Xeon), so a prompt of about 200 tokens fed one by one would take about 1.2 s and miss TTFA ≤ 500 ms.
- `acoustic.go`: 1-layer local transformer (`slot_pos_emb [17, 768]`, QKV `[2304, 768]`, 8 heads × 96 dim, QK-RMSNorm, SwiGLU `2048`), autoregressive across 16 RVQ slots using `audio_embeddings.0..15 [1024, 768]` (tied output heads).
- `model.go`: exact VieNeu v3-Turbo prompt layout (matching `VieNeu-TTS-Rust`'s `candle_v3_turbo.rs` token ordering and audio ref code embedding sum); `GenerateFrames` includes short-clip / max-length retry safeguards; `GenerateFramesStream` skips mid-sentence retries and checks `ctx.Done()` before every frame.

- [ ] **Step 4: Run tests, verify logit parity (`cosine >= 0.9999`), and confirm early full-pipeline RTF & TTFA gate**

Run:
```bash
CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go test ./internal/kernels ./internal/v3turbo -v
CGO_ENABLED=0 go test ./internal/kernels
CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go test ./internal/kernels -run '^$' -bench 'MatMulQ8F32Transpose|MatVecQ8F32' -benchmem
CGO_ENABLED=1 GOAMD64=v3 GOEXPERIMENT=simd go test -race ./internal/kernels ./internal/v3turbo -v
```
Verify:
1. Logit parity (`cosine >= 0.9999`) against reference model dump on the same `q8.gguf` prompt.
2. Pre-phonemized Vietnamese sentence synthesizes clear 48 kHz speech via `v3turbo` + `moss`.
3. Measured offline RTF ≤ 0.50 and streaming TTFA ≤ 500 ms / RTF ≤ 0.70 on normal load with the prompt prefill time logged on its own (tune SIMD kernels / MOSS streaming window here if needed before starting Task 7!).
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add internal/kernels internal/v3turbo
git commit -m "feat(v3turbo): implement pure-Go tokenizer, VieNeu v3-Turbo model, logit parity, and early speed gate"
```

---

### Task 7: Pure-Go `SEAP` v1/v2 Dictionary & Vietnamese `sea-g2p` `v0.13.1` Port (`internal/g2p`)

**Files:**
- Create: `internal/g2p/seap.go`, `internal/g2p/reutil.go`, `internal/g2p/vi_tables.go`, `internal/g2p/vi_num.go`, `internal/g2p/vi_math.go`, `internal/g2p/vi_datetime.go`, `internal/g2p/vi_units.go`, `internal/g2p/vi_misc.go`, `internal/g2p/vi_technical.go`, `internal/g2p/vi_normalize.go`, `internal/g2p/g2p.go`
- Test: `internal/g2p/g2p_test.go`, `internal/g2p/testdata/vi_parity_v0131.json`

**Interfaces:**
- Consumes: Go standard library only (UTF-8 / Unicode `unicode` package; small stdlib NFC table covering Latin + Vietnamese combining marks).
- Produces:
  - `type Dict struct{ ... }` (`OpenDict(path string) (*Dict, error)`, `(d *Dict) LookupMerged(word string) (string, bool)`, `(d *Dict) LookupCommon(word string) (vi, en string, ok bool)`, `(d *Dict) Close() error`)
  - `type Pipeline struct{ ... }` (`NewPipeline(dictPath string) (*Pipeline, error)`, `(p *Pipeline) Normalize(text string) string`, `(p *Pipeline) Phonemize(text string) string`, `(p *Pipeline) Close() error`)

- [ ] **Step 1: Write failing tests in `internal/g2p/g2p_test.go` (including Unicode `\b`, lookarounds, and `v0.13.1` corpus)**

```go
func TestSEAPv2SyntheticDict(t *testing.T) {
	// Build a minimal SEAP v2 binary with 3 merged entries + 1 common (vi, en) entry -> OpenDict & verify binary search.
}

func TestUnicodeWordBoundaryAndLookaroundHelpers(t *testing.T) {
	// Verify reutil.go matches Rust regex \w / \b semantics where Go RE2 \b fails:
	// - "độ ẩm 80" matches word "ẩm" cleanly (unlike ASCII \bẩm\b)
	// - "50m²" matches m\b and "1½" treats '²' and '½' as NON-word runes (IsDigit, NOT IsNumber)
	// - combining marks (NFD accents) count as word runes via unicode.IsMark
	// - "âm âm 5" collapses double âm
	// - lookbehind/lookahead rules ("(a+b)!", "Q. 1", "10/02/2026", "-5%") match left-to-right without missed adjacent matches.
}

func TestVietnameseV0131NormalizationAndG2P(t *testing.T) {
	// Verify v0.13.1-specific behavior including "Đi đâu thế?", math expressions ("x^2 + 3! = 10"),
	// numbers ("125.000đ", "2026"), dates/times ("31/12/2026", "14h30"), units ("50km/h", "25°C"),
	// brands/abbreviations ("TP.HCM", "VNĐ"), mixed En-Vi ("chạy model trên CPU và API"),
	// and emotion cues ("[cười]", "[hắng giọng]").
}

func TestPathologicalTextInputs(t *testing.T) {
	// Review Focus #3:
	// "", "   \t\n", "…...", "😀🚀你好\x00\x07", "[unknown_tag]", "<en>unclosed", 10000-char unpunctuated string
	// -> Normalize and Phonemize never panic.
}

func TestV0131DifferentialParityCorpus(t *testing.T) {
	// If .scratch/vieneu-app/engine/sea_g2p.bin exists:
	// Load internal/g2p/testdata/vi_parity_v0131.json (harvested from pnnbao97/sea-g2p v0.13.1
	// tests/python/test_normalize.py, test_phonemize.py, test_punc_norm.py, test_math.py,
	// test_bilingual_phonemize.py, test_vi_*.py, tests/vi_*.rs + Vietnamese novel excerpts — hundreds of cases)
	// and assert 100% exact Normalize + Phonemize parity against recorded v0.13.1 outputs.
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `CGO_ENABLED=0 go test ./internal/g2p -v`
Expected: FAIL

- [ ] **Step 3: Port `pnnbao97/sea-g2p` `v0.13.1` Vietnamese pipeline strictly (NOT `0.10.0`)**

Port strictly from upstream **`pnnbao97/sea-g2p` tag `v0.13.1`** (`src/{core/dict.rs,punc.rs,g2p/mod.rs,lang/vi/*,lang/en/top_words.rs}` — do NOT copy rules from `VieNeu-TTS-Rust`'s bundled `0.10.0`):
- `seap.go`: read `SEAP` v1 (32-byte header) and v2 (48-byte header) via `os.ReadFile`, binary-search `merged` & `common` sorted offset tables.
- `reutil.go`: implement `IsWordRune(r rune) bool` as `unicode.IsLetter(r) || unicode.IsMark(r) || unicode.IsDigit(r) || r == '_'` (matching Rust `regex` `\w` — specifically NOT `unicode.IsNumber`, so `'²'` and `'½'` in `"50m²"` stay non-word runes), `BoundaryRule` with `LeftWord`, `RightWord`, `Before func(prefix string) bool`, `After func(suffix string) bool`, and a left-to-right scanning `ReplaceAllFunc` that advances by 1 rune on rejected boundary checks and past `matchEnd` on accepted matches. Never use Go RE2 `\b` around Vietnamese or Unicode words.
- `vi_*.go` & `g2p.go`: port all `v0.13.1` Vietnamese modules including `math.rs` (`vi_math.go`), `brands.tsv`, `punc.rs`, exact normalization pass order, `propagate_language`, and DP `segment_oov` with `EN_TOP_WORDS` and `VI_BIGRAMS`. Preserve recognized inline emotion cues (`[cười]`, `[hắng giọng]`, etc.) as their `<|emotion_N|>` special token strings so `v3turbo.Tokenizer.Encode` maps them directly to token IDs `8..15`.

- [ ] **Step 4: Generate `testdata/vi_parity_v0131.json` from `libsea_g2p_rs.so` `v0.13.1` and achieve 100% corpus parity**

Use a temporary Python/ctypes script against `.scratch/vieneu-app/engine/libs-vk/libsea_g2p_rs.so` (`v0.13.1`) + `sea_g2p.bin` to record ground-truth `normalize` and `phonemize` outputs for all Vietnamese cases extracted from `pnnbao97/sea-g2p` `v0.13.1`'s `tests/python/test_*.py` & `tests/vi_*.rs` plus real Vietnamese novel excerpts (several hundred cases) into `internal/g2p/testdata/vi_parity_v0131.json` (delete the temporary script afterward). Run:
```bash
CGO_ENABLED=0 go test ./internal/g2p -v
CGO_ENABLED=1 go test -race ./internal/g2p -v
```
Fix every divergence until 100% exact parity passes.
Expected: PASS, 100% parity across the full `v0.13.1` corpus.

- [ ] **Step 5: Commit**

```bash
git add internal/g2p
git commit -m "feat(g2p): port Vietnamese sea-g2p v0.13.1 with Unicode boundary helpers and parity corpus"
```

---

### Task 8: Pure-Go CAM++ Speaker Encoder (`internal/speaker`)

**Files:**
- Create: `internal/speaker/onnx_weights.go`, `internal/speaker/campplus.go`
- Modify: `internal/kernels/conv.go` (add `AvgPool1D`)
- Test: `internal/speaker/speaker_test.go`, `internal/kernels/kernels_test.go` (`AvgPool1D`)

**Interfaces:**
- Consumes: `internal/audio` (`TrimSilence`, `ResampleSinc`, `KaldiFbank80`), `internal/kernels` (`Conv1D`, `Conv2D`, `BatchNorm1D`, `BatchNorm2D`, `MatVecF32`, `Pool`).
- Produces:
  - `type Encoder struct{ ... }`
  - `func LoadONNX(path string, pool *kernels.Pool) (*Encoder, error)`
  - `func (e *Encoder) Extract(samples []float32, sampleRate int) ([]float32, error)` (trims leading/trailing silence, caps to 30 s, resamples to 16 kHz, returns `[192]float32` speaker embedding)
  - `AvgPool1D` in `internal/kernels` (fixed-segment average pool of `cam_layer`)

- [ ] **Step 1: Write failing tests in `internal/speaker/speaker_test.go`**

```go
func TestParseONNXInitializersSynthetic(t *testing.T) {
	// Build minimal ONNX ModelProto wire bytes with 2 Float32 TensorProtos (1 raw_data, 1 float_data)
	// -> verify parseONNXInitializers extracts exact tensor names, dims, and float32 values.
}

func TestCAMPPForwardShapeAndParity(t *testing.T) {
	// Construct tiny synthetic CAM++ weights or load local speaker_encoder.onnx if cached:
	// Verify Extract returns 192 finite float32 values, deterministic across 2 runs,
	// and when reference voice WAV is present in .scratch/vieneu-app/engine/,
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
- Trim leading/trailing silence (`audio.TrimSilence`), cap input to 30 s, resample mono to 16 kHz via `audio.ResampleSinc`, compute 80-bin fbank via `audio.KaldiFbank80`, run CAM++ forward pass.

- [ ] **Step 4: Run tests and verify parity against real `speaker_encoder.onnx`**

Run:
```bash
CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go test ./internal/speaker -v
CGO_ENABLED=1 GOAMD64=v3 GOEXPERIMENT=simd go test -race ./internal/speaker -v
```
Verify cosine similarity ≥ 0.9999 against upstream ONNX Runtime on a sample WAV from `.scratch/vieneu-app/engine/nghe-thu/xuan_vinh.wav` (using a temporary Python check deleted afterward).
Expected: PASS, cosine ≥ 0.9999.

- [ ] **Step 5: Commit**

```bash
git add internal/speaker internal/kernels
git commit -m "feat(speaker): add pure-Go ONNX initializer reader and CAM++ speaker encoder"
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
  - `var ErrSIMDRequired = errors.New(...)`
  - `func SIMDEnabled() bool` / `func KernelBackend() string`
  - `type Options struct { Home, ModelVariant, ModelPath, DictPath, VoicesDir, SpeakerEncoderPath string; Threads int; AutoDownload, AllowScalar, RequireSIMD bool; Logger *slog.Logger }`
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

func TestLeadingSilenceIsTrimmed(t *testing.T) {
	// Near silence before the first sound is cut to about 50 ms, offline and streaming alike;
	// a soft first consonant survives; audio that stays silent is not held back forever.
}

func TestSIMDGuardrailOptions(t *testing.T) {
	// When !SIMDEnabled(): Open with RequireSIMD:true returns ErrSIMDRequired;
	// Open without AllowScalar logs a warning containing "GOEXPERIMENT=simd".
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

- `engine.go`:
  - Check `kernels.SIMDEnabled()` at `Open`: if `false` and `opts.RequireSIMD`, return `ErrSIMDRequired`; if `false` and `!opts.AllowScalar`, log a clear warning with exact rebuild flags (`GOAMD64=v3 GOEXPERIMENT=simd` on AMD64, `GOEXPERIMENT=simd` on ARM64).
  - Serialize active inference with a context-aware semaphore (`chan struct{}` of size 1 so queued callers exit immediately on `ctx.Done()` without waiting for the running job).
- `Synthesize`: chunk text → `g2p.Phonemize` → `v3turbo.Tokenizer.Encode` → `v3turbo.GenerateFrames` (offline w/ retries) → `moss.DecodeFull` → `audio.TimeScale` (bypass if `speed == 1.0`) → `audio.CrossfadeAppend` + pause insertion.
- Leading silence: the model starts an utterance with about 0.5 s of near silence (0.58 s measured in the first WAV of Task 6), which a listener waits through on top of TTFA. Trim it at the start of the whole result, keeping some 50 ms before the first sound so that no soft consonant is cut; pauses between chunks are set by pause insertion, not by this silence.
- `SynthesizeStream`: chunk text → `g2p.Phonemize` → `v3turbo.Tokenizer.Encode` → `v3turbo.GenerateFramesStream` feeding `moss.StreamDecoder` every stream window → `audio.StreamTimeScaler` (bypass if `speed == 1.0`) → invoke `onChunk`. Trim the leading silence here too, before the first `onChunk`: hold back near-silent samples until the first sound (at most 1 s, then emit what there is) and count TTFA to the first audible sample.
- `CloneVoice`: lazily load `speaker_encoder.onnx` (via `assets.ResolveSpeakerEncoder`, offline unless `AutoDownload`) once via `sync.Mutex`, decode WAV (`audio.ReadWAV`), trim leading/trailing silence (`audio.TrimSilence`) for CAM++ (`Extract`), and trim + valley-cut to ≤ 8.0 s (`audio.TrimRefAudio`) at 48 kHz (`audio.ResampleSinc`) for `moss.Encode`.
- `SaveVoice`/`DeleteVoice`: enforce strict voice name allowlist `^[a-zA-Z0-9_-]{1,64}$` so voice storage can never escape `CustomVoicesDir`.

- [ ] **Step 4: Run SIMD, scalar, and race tests**

Run:
```bash
CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go test . -v
CGO_ENABLED=1 GOAMD64=v3 GOEXPERIMENT=simd go test -race . -v
CGO_ENABLED=0 go test -run TestSIMDGuardrailOptions . -v
```
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add types.go chunker.go voices.go engine.go engine_test.go
git commit -m "feat(sdk): add thread-safe pure-Go vieneu Engine SDK with streaming, cloning, and SIMD guardrails"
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
  - *(Added after this plan, with Task 11:)* `vieneu serve --allow-host NAME` and a check of the Host header, `newServerHandler(svc ttsService, hosts ...string)`: a web site can point its own name at 127.0.0.1 (DNS rebinding) and then passes for the server itself, past `http.CrossOriginProtection`.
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
- `main.go`: clean Go `flag.FlagSet` per subcommand (`speak`, `stream`, `clone`, `voices`, `download`, `serve`) with clear usage text, non-zero exit codes on error, and a loud stderr warning if `!vieneu.SIMDEnabled()`.

- [ ] **Step 4: Run pure-Go and race tests**

Run: `CGO_ENABLED=0 go test ./cmd/vieneu -v && CGO_ENABLED=1 go test -race ./cmd/vieneu -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add cmd/vieneu
git commit -m "feat(cli): add vieneu CLI and OpenAI-compatible 48 kHz HTTP server"
```

---

### Task 11: Full End-to-End Verification, Final Benchmarks & Documentation

**Files:**
- Create: `e2e_test.go`
- Modify: `README.md`

**Interfaces:**
- Consumes: root package `vieneu` and `cmd/vieneu`.
- Produces: verified standalone static binary (`CGO_ENABLED=0`, zero `CgoFiles`, AMD64 + ARM64 SIMD buildable), measured RTF/TTFA benchmark suite, and complete v1 `README.md`.

- [ ] **Step 1: Write end-to-end integration & benchmark tests in `e2e_test.go`**

```go
func TestEndToEndSynthesizeStreamAndClone(t *testing.T) {
	// Guarded by local asset availability (.scratch/vieneu-app/engine/ or VIENEU_HOME):
	// 1. Open Engine offline (verify zero network access).
	// 2. Synthesize a multi-sentence Vietnamese + English sentence with xuan_vinh -> valid 48 kHz WAV > 2 s, finite RMS.
	// 3. SynthesizeStream -> measure TTFA (assert <= 500 ms on normal load) and RTF (assert <= 0.70).
	// 4. CloneVoice from a 48 kHz sample WAV (padded with leading/trailing silence) -> SaveVoice -> Synthesize -> valid WAV.
}

func BenchmarkSynthesizeOffline(b *testing.B) // reports ms/op and RTF custom metric
func BenchmarkSynthesizeStream(b *testing.B)  // reports TTFA and streaming RTF custom metrics
```

- [ ] **Step 2: Build standalone static binary (AMD64 + ARM64 cross-compile) and verify zero native dependencies**

Run:
```bash
test -z "$(go list -f '{{range .CgoFiles}}{{.}}{{end}}' ./...)"
CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go build -o /tmp/vieneu-bin ./cmd/vieneu
file /tmp/vieneu-bin && (ldd /tmp/vieneu-bin 2>&1 || true)
rm -f /tmp/vieneu-bin
GOOS=darwin GOARCH=arm64 CGO_ENABLED=0 GOEXPERIMENT=simd go build ./...
GOOS=linux GOARCH=arm64 CGO_ENABLED=0 GOEXPERIMENT=simd go build ./...
```
Expected: zero `CgoFiles`, statically linked ELF binary (`not a dynamic executable`), ARM64 macOS & Linux SIMD builds succeed cleanly.

- [ ] **Step 3: Run full test suites (pure-Go SIMD, pure-Go scalar, race detector) + benchmarks**

Run:
```bash
CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go test ./...
CGO_ENABLED=0 go test ./...
CGO_ENABLED=1 GOAMD64=v3 GOEXPERIMENT=simd go test -race ./...
CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go test -run TestEndToEnd -bench BenchmarkSynthesize -v .
```
Expected: all tests PASS; measure and record real RTF (target ≤ 0.50 offline, ≤ 0.70 streaming) and TTFA (target ≤ 500 ms) alongside `uptime` host load. Confirm `.scratch/vieneu-app/prototype/doc-truyen/` is completely unmodified.

- [ ] **Step 4: Rewrite `README.md` for `vieneu-tts-go` v1**

Document features, prominent SIMD build commands (`GOAMD64=v3 GOEXPERIMENT=simd` on AMD64, `GOEXPERIMENT=simd` on ARM64 / Apple Silicon, `make build`) with an explicit note on why plain `go get` / `go build` warns about scalar fallback, `vieneu download`, CLI examples (`speak`, `stream`, `clone`, `serve`), Go SDK usage snippet, OpenAI `/v1/audio/speech` curl examples, CPU-only notes, and Apache-2.0 license.

- [ ] **Step 5: Commit**

```bash
git add e2e_test.go README.md
git commit -m "test(e2e): add end-to-end benchmarks and update README for vieneu-tts-go v1"
```
