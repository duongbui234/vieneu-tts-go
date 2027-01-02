# Design: `vieneu-tts-go` — Pure-Go VieNeu-TTS v3-Turbo Engine, SDK, CLI & API Server

Date: 2026-12-31
Status: Approved
Changed since: sections 5.3 and 6.1 by [the design of 2027-01-02](2027-01-02-g2p-tot-hon-design.md). The G2P is to read better than `sea-g2p` `v0.13.1`, no longer exactly like it.

## 1. Intent & Sequencing

Build `vieneu-tts-go` as a standalone, **100% pure-Go** counterpart to `VieNeu-TTS-Rust`: a self-contained Go inference engine, importable Go library, CLI, and OpenAI-compatible HTTP server for **VieNeu-TTS v3-Turbo (48 kHz Vietnamese TTS)** with zero `cgo` and zero native `.so`/`.dylib`/`.dll` runtime dependencies.

**Why:** The author wants to build the entire stack in Go ("build tất cả mọi thứ với golang") — owning the full TTS pipeline end-to-end in pure Go rather than wrapping C++/Rust inference binaries.

**Two-project order:**
1. **Project 1 (this design):** `vieneu-tts-go` — pure-Go core engine (including zero-shot voice cloning and Vietnamese G2P), Go SDK, CLI, and OpenAI-compatible HTTP server.
2. **Project 2 (future, separate design):** Personal web application for story reading (`đọc truyện`) and English-to-Vietnamese video dubbing (`thuyết minh`), built directly on top of Project 1's Go SDK.

**Preservation constraint:** The existing throwaway web prototype in `.scratch/vieneu-app/prototype/doc-truyen/` (and its supporting engine files in `.scratch/vieneu-app/engine/`) **must remain untouched and runnable** while Project 1 is built so the user can continue using it in the meantime.

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **100% pure Go at runtime (`CGO_ENABLED=0`):** single Go binary with no `cgo`, no `purego` calls to native shared libraries, and no subprocess calls to Python/Rust/ONNX Runtime.
- **Real-time CPU synthesis on AMD64 & ARM64:** under normal CPU load using Go 1.27.5's `simd/archsimd` (`GOAMD64=v3 GOEXPERIMENT=simd` on AMD64; `GOEXPERIMENT=simd` on ARM64, including macOS Apple Silicon & Linux ARM64), target on the author's i7-12700H:
  - Full-utterance (`Synthesize`): **RTF ≤ 0.50**
  - Intra-sentence streaming (`SynthesizeStream`): **TTFA ≤ 500 ms** and **RTF ≤ 0.70** *(designer's call: concrete latency budgets aligned with spike measurements)*
  - Plus a build-tagged pure-Go scalar fallback that never runs silently: `Open` and CLI commands warn clearly to stderr when built without `GOEXPERIMENT=simd` (pointing to the exact build flags), and callers can enforce SIMD via `Options{RequireSIMD: true}`.
- **Complete VieNeu-TTS v3-Turbo (48 kHz) inference** from the upstream packed `audiocpp` GGUF files (`vieneu-v3-turbo-q8_0.gguf`, 180 MB; and `vieneu-v3-turbo-bf16.gguf`, 278 MB).
- **Preset voices + pure-Go zero-shot voice cloning:** support built-in preset voices (`ref_codes.txt` + `speaker.emb.txt`), instant cloning from a WAV clip (trimming leading/trailing silence and valley-trimming clips > 8 s before encoding), and saving cloned voices locally for reuse. Voice cloning runs 100% in pure Go using the MOSS Encoder (already packed inside the GGUF) and a pure-Go **CAM++ (`CAMPPlus`)** speaker encoder reading weights directly from upstream `speaker_encoder.onnx` (28.3 MB).
- **Pure-Go Vietnamese G2P:** port the Vietnamese pipeline exclusively from upstream **`pnnbao97/sea-g2p` `v0.13.1`** (NOT `VieNeu-TTS-Rust`'s bundled `0.10.0`, which differs on cases like `"Đi đâu thế?"`) — covering text normalization for numbers, math (`math.rs`), dates, times, units, currency, brands/abbreviations, technical tokens, inline emotion tags, English code-switching words, bigram table, and phoneme conversion — with explicit Unicode word-boundary and lookaround helpers (avoiding Go RE2's ASCII-only `\b`), backed by a pure-Go `SEAP` v1/v2 reader for the upstream `sea_g2p.bin` (60 MB) phoneme lexicon.
- **Ergonomic 3-way interface:**
  1. Importable Go SDK (`vieneu`).
  2. Standalone CLI (`vieneu speak`, `vieneu stream`, `vieneu clone`, `vieneu voices`, `vieneu download`, `vieneu serve`).
  3. Pragmatic OpenAI-compatible 48 kHz HTTP server (`POST /v1/audio/speech` with 48 kHz WAV and chunked streaming 48 kHz `s16le` PCM, `POST /v1/voices/clone`, `GET /v1/voices`, `GET /v1/models`, `GET /health`).
- **Offline-by-default runtime & interactive responsiveness:** zero outbound network traffic during normal `Open`/`Synthesize`/`CloneVoice`/`serve` execution (assets managed via `vieneu download` or explicit opt-in `AutoDownload: true`), immediate cancellation via `context.Context` (including HTTP client disconnect), ~1 ms voice switching without reloading model weights, automatic long-text chunking with natural pauses, and pure-Go pitch-preserving speaking-rate control (`0.5×–2.0×`, including stateful streaming WSOLA).

### Non-Goals (Out of v1)
- **VieNeu `v3-Nano` (ONNX 24 kHz)** — out of v1 (even `VieNeu-TTS-Rust` embeds ONNX Runtime C++ for it).
- **GPU execution (Vulkan / CUDA / Metal)** — pure-Go CPU only in v1.
- **Reference audio denoiser (`denoiser.onnx`, 42.6 MB)** — *(designer's call: omit from v1 to avoid porting a third neural architecture; accept clean WAV clips directly and leave optional pure-Go denoising for v2)*.
- **Non-Vietnamese `sea-g2p` languages** (`th`, `id`, standalone `en` mode) — only Vietnamese (with its built-in bilingual En–Vi handling) is ported in v1.
- **Built-in `ffmpeg` transcoding to MP3/Opus/FLAC** — v1 outputs 48 kHz WAV and raw 16-bit/float32 PCM natively in Go.
- **JSON stdin/stdout worker protocol** — callers in Go import the SDK directly; other languages use the HTTP API or CLI.
- **Web UI, audiobook chapters, or video dubbing** — deferred to Project 2.
- **Keeping `moc0/` on `main`** — the old ONNX spike directory `moc0/`, its two GitHub Actions workflows (`.github/workflows/moc0.yml` and `.github/workflows/nghe-mu.yml`), and its `onnxruntime_go` dependency in `go.mod` will be removed when v1 begins (history remains in git), replaced by `.github/workflows/ci.yml` running pure-Go tests across Linux x64, Linux ARM64, and macOS Apple Silicon, and `/.scratch/` will be added to `.gitignore`.

### Anti-Goals (Failure Modes to Avoid)
- Introducing any `cgo`, native `.so`/`.dylib`/`.dll` loading, or hidden runtime subprocesses.
- Shipping a pure-Go engine that cannot keep up with real-time speech (RTF ≥ 1.0 on idle/normal AMD64) or produces noticeably degraded pronunciation/audio relative to `VieNeu-TTS-Rust` / `audio.cpp`.
- Heap allocation churn inside per-token decode kernels causing GC pauses during streaming.
- Modifying or breaking `.scratch/vieneu-app/prototype/doc-truyen/`.

## 3. Constraints & Verified Technical Findings

### Toolchain & Hardware
- Local toolchain: `go 1.27.5` (`linux/amd64`); production binaries and pure-Go tests build with `CGO_ENABLED=0` (zero `import "C"` in repository code). Race-detector tests (`go test -race`) require `CGO_ENABLED=1` on Linux because Go's race runtime uses cgo.
- Author's target machine: Intel Core i7-12700H (6 P-cores / 12 threads + 8 E-cores = 20 logical CPUs, AVX2 + FMA + F16C + AVX-VNNI, **no AVX-512**), 38 GB RAM, Linux x86_64.
- **Verified SIMD constraint (from throwaway spike in `.scratch/vieneu-app/spike-purego/`):**
  - Go 1.27.5 provides `simd/archsimd` under `GOEXPERIMENT=simd` for **both AMD64 (`ops_amd64.go`: AVX2/AVX-512 `Float32x8`/`Int8x32`) and ARM64 (`ops_arm64.go`: NEON `Float32x4`/`Int8x16`, enabling macOS Apple Silicon & Linux ARM64)**, despite an outdated comment in `archsimd/doc.go`.
  - On AMD64, **must build with `GOAMD64=v3 GOEXPERIMENT=simd`** and **must not mix scalar Go `float32` arithmetic inside AVX2 vector loops**, because Go emits legacy non-VEX SSE (`MOVSS`/`MULSS`) for scalar floats, triggering Intel AVX-SSE transition penalties (measured 8–10× slowdown in the spike).
  - Because `go get` / plain `go build` defaults to `GOEXPERIMENT` unset (falling back to scalar kernels that are ~6–10× slower and may miss real-time), the SDK and CLI must surface scalar mode visibly (warning on startup + `SIMDEnabled()`/`KernelBackend()` + `Options.RequireSIMD`), and the repo must include a `Makefile` and build docs with the exact flags.
  - `Q8_0 × FP32` (`q8f32_simd`) outperformed `Q8_0 × Q8_0` multi-threaded while achieving exact FP32 numerical parity (`maxAbs=0.000000`, `cosine=1.0000000`, `0.0 allocs/op`).
  - Under heavy background load (`load average ~16.7`) on 8 threads, the unoptimized spike measured:
    - GGUF load (`q8.gguf`, 180 MB, 539 tensors, 5 embedded files): **161 ms**
    - Backbone (12 Qwen3 layers, 85 Q8_0 mats = 111.5 MB): **7.48 ms / 80 ms frame (0.094 RTF, 15.6 GB/s)**
    - Backbone non-linear (KV-cache attn `seq=128` + SwiGLU, 1 thread): **2.81 ms / frame (0.035 RTF)**
    - Acoustic Decoder (1 layer × 16 slots + 1024×768 head): **11.89 ms / frame (0.149 RTF)**
    - MOSS Decoder linear (56 F16→F32 mats, 25 frames = 2.0 s audio): **305.6 ms (0.153 RTF)**
    - MOSS `decoder.7` causal attention (scalar `math.Exp`): **576.6 ms (0.288 RTF)** — bottlenecked by 10M scalar `float64` `math.Exp` calls; replacing with vectorized AVX2 polynomial `exp` + tiled attention brings total normal-load RTF into the **~0.35–0.45** range.
- **CPU contention reality:** Pure-Go CPU inference has the same CPU-contention behavior measured on `VieNeu-TTS-Rust` (when heavy Docker/test workloads saturate CPU cores, RTF degrades because there is no GPU fallback).

### Upstream Model Artifacts (Verified from Hugging Face & Local `.scratch`)
All data artifacts are downloaded explicitly via `vieneu download` (or SDK `Download()` / opt-in `Options{AutoDownload: true}`), never committed to git, and verified offline against a **pinned manifest** (pinned Hugging Face commit + GitHub release tag + hardcoded SHA-256 checksums *(designer's call: enables 100% offline integrity checks and `ListVoices()` without HF API calls)*). Every path can also be overridden locally:
1. **Main TTS + MOSS Codec GGUF (`pnnbao-ump/VieNeu-TTS-v3-Turbo`, pinned commit):**
   - Default: `gguf/vieneu-v3-turbo-q8_0.gguf` (187,917,664 bytes, verified SHA-256 `a60569e5d7dd6f24cbb7bb2e7c472bb988ad19563a4e78f0cc67cc53fd189bb4`; 539 tensors: 154 backbone, 11 acoustic, 128 MOSS decoder, 128 MOSS encoder, 118 MOSS quantizer/other; plus 5 embedded JSON files: `config.json`, `speech_tokenizer/config.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`).
   - High-precision option: `gguf/vieneu-v3-turbo-bf16.gguf` (292,024,704 bytes).
2. **Preset Voices (`pnnbao-ump/VieNeu-TTS-v3-Turbo`, pinned commit):** `gguf/voices/<voice_id>/{ref_codes.txt, speaker.emb.txt}` enumerated in the pinned manifest (e.g., `xuan_vinh`, `doan_trang`, `minh_quan_pro`, etc.).
3. **Phoneme Lexicon (`pnnbao97/sea-g2p`, pinned release `v0.13.1`):** `sea_g2p.bin` (60 MB, `SEAP` v2 binary format, verified SHA-256 `4346e690d0711ebc5231e7a42c5c88aaf6e40377e894b4617c018fd81c6f4096`) *(designer's call: treat as a downloaded data artifact like GGUF rather than embedding 60 MB in the Go binary, keeping the binary small while achieving 100% phoneme parity on Vietnamese + En–Vi code-switching)*.
4. **Speaker Encoder for Voice Cloning (`pnnbao-ump/VieNeu-TTS-v3-Turbo`, pinned commit):** `speaker_encoder.onnx` (28,303,423 bytes) — verified by protobuf inspection to be **CAM++ (`CAMPPlus`)** (617 initializers, input `[1, T, 80]`, output `[1, 192]`), NOT ECAPA-TDNN.

### Licensing
- Repository license remains **Apache-2.0** (`LICENSE`, `NOTICE`).
- Retain proper attribution in `NOTICE` for VieNeu-TTS (Apache-2.0), MOSS-Audio-Tokenizer-Nano, `sea-g2p` (Apache-2.0), 3D-Speaker CAM++, and reference ideas from `VieNeu-TTS-Rust` (Apache-2.0).

## 4. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
|---|---|---|---|
| **1. 100% Pure Go (All-at-once v1)** | Write GGUF loader, Go 1.27 `simd/archsimd` kernels (AMD64 + ARM64), Qwen3 + Acoustic + MOSS (Decoder & Encoder), CAM++ ONNX-weight runner, Vietnamese `sea-g2p` v0.13.1 port, SDK, CLI & HTTP server in Go (`CGO_ENABLED=0`). | Largest implementation effort; CPU-only (slows under heavy host load); requires `GOEXPERIMENT=simd` at build time for real-time speed (non-SIMD `go get` builds warn loudly instead of failing silently). Gives 100% pure Go single binary with zero native dependencies and full ownership. | **Chosen by user** (after spike proved real-time feasibility). |
| **1b. Pure Go in 2 stages** | Stage 1 builds pure-Go model + MOSS while temporarily calling `libsea_g2p` via `purego`; Stage 2 ports `sea-g2p` to Go. | Isolates neural-net math bugs from G2P bugs earlier, but introduces temporary native `.so` glue in Stage 1. | Rejected by user (wants pure Go from start; `.scratch` binaries still serve as external offline test oracles). |
| **2. Dual-backend Go (Pure Go + optional `audio.cpp` GPU)** | Pure-Go engine as default + optional `purego` adapter to `libaudiocpp` for Intel Iris Xe Vulkan GPU under heavy load. | Keeps smooth playback during heavy test/Docker runs, but retains C++ shared library coupling inside the repo. | Rejected by user. |
| **3. Ollama-style Go wrapper over `audio.cpp`** | Go for SDK/CLI/API only; C++ `audio.cpp` for all inference and G2P. | Fastest to ship and keeps Vulkan GPU, but contradicts the core goal of building everything in Go. | Rejected by user. |

## 5. System Architecture & Component Specification

### High-Level Pipeline

```
Text (+ voice name OR ref WAV)
   │
   ├─► [1. Text Chunker & G2P (pure Go sea-g2p/vi)]
   │        normalize numbers/dates/units/abbrevs/En-Vi → IPA phonemes → token IDs
   │
   ├─► [2. Voice Resolver]
   │        ├─ Preset / saved voice: load ref_codes [T_ref, 16] + speaker_emb [192]
   │        └─ Instant clone (WAV):
   │             ├─ 16 kHz sinc resample → Kaldi 80-bin fbank (Povey, mean-norm) → CAM++ → speaker_emb [192]
   │             └─ 48 kHz sinc resample (≤ 8 s) → MOSS Encoder → ref_codes [T_ref, 16]
   │
   ├─► [3. VieNeu v3-Turbo Autoregressive Generator (pure Go + simd/archsimd)]
   │        xvec_proj (192→768) + prompt prefill → loop per 80 ms frame (check ctx.Done()):
   │          • 12-layer Qwen3 GQA Semantic Backbone (hidden=768, 12H/4KV, QK-RMSNorm, RoPE, KV-cache)
   │          • 1-layer Local Acoustic Decoder (16 RVQ slots, 8H×96, learned slot_pos_emb, KV-cache)
   │        → emits RVQ frame [16]int32 (12.5 frames/sec)
   │
   ├─► [4. MOSS-Audio-Tokenizer-Nano Decoder (pure Go + simd/archsimd)]
   │        RLFQ lookup → 4 Patch/Unpatch + Causal Transformer stages (50→100→200→400 Hz)
   │        → 48 kHz audio (full-utterance or stateful streaming chunks)
   │
   └─► [5. Audio Post-Processing & Delivery]
            WSOLA/TD-PICOLA speed (0.5×–2.0×) → chunk crossfade → WAV / PCM stream
            exposed via Go SDK (`vieneu`), CLI (`cmd/vieneu`), and HTTP API (`/v1/audio/speech`)
```

### Component Details

#### 5.1 GGUF Loader & Model Asset Manager
- Pure-Go GGUF v2/v3 reader handling `audiocpp` conventions:
  - Resolve canonical tensor names via `audiocpp.tensor_names`, ranks via `audiocpp.tensor_ranks`, and PyTorch shapes via `audiocpp.tensor_shapes`.
  - Extract embedded files via `audiocpp.embedded_files.{names, offsets, data}` (`config.json`, `speech_tokenizer/config.json`, `tokenizer.json`, etc.).
  - Decode `Q8_0` (unpacked at load time into aligned `[]float32` scales + `[][32]int8` blocks for cache-friendly SIMD loads), `F16`, `BF16`, and `F32`.
- Model & voice cache manager (**offline by default**):
  - Default cache dir (`$XDG_CACHE_HOME/vieneu-tts-go` or `$HOME/.cache/vieneu-tts-go`), overridable via config/env/flag (`VIENEU_HOME` / `--model-dir`, plus direct overrides `--model`, `--dict`, `--voices-dir`, `--speaker-encoder`).
  - Runtime calls (`Open`, `Synthesize`, `CloneVoice`, `vieneu serve`, `vieneu speak`) perform **strictly local disk I/O** and never initiate network connections unless the caller explicitly sets `Options{AutoDownload: true}`. Missing assets return a typed error (`ErrAssetMissing`) naming the file and instructing `vieneu download`.
  - Explicit `Download(ctx, opts)` SDK function and `vieneu download` CLI download `vieneu-v3-turbo-q8_0.gguf` (or `bf16`), preset voices, `sea_g2p.bin`, and `speaker_encoder.onnx` from the pinned upstream manifest with SHA-256 verification, lockfile safety, and atomic rename.

#### 5.2 Pure-Go Compute Kernels (`simd/archsimd` AMD64 + ARM64 + Scalar Fallback)
- Build-tagged implementation:
  - `goexperiment.simd && amd64.v3`: AVX2+FMA kernels using `simd/archsimd` (`Float32x8`, `Int8x32`), requiring **both** `GOEXPERIMENT=simd` and `GOAMD64=v3` (or `v4`). Building with `GOEXPERIMENT=simd` alone (default `GOAMD64=v1`) automatically falls back to scalar so callers never silently hit the 8–10× AVX-SSE transition slowdown without a warning.
  - `goexperiment.simd && arm64`: NEON kernels using `simd/archsimd` (`Float32x4`, `Int8x16`), compiled with `GOEXPERIMENT=simd` (covers macOS Apple Silicon & Linux ARM64).
  - Fallback (`!(goexperiment.simd && (amd64.v3 || arm64))`): portable pure-Go scalar kernels with identical math; exports `SIMDEnabled() bool` and `KernelBackend() string` so callers never hit slow scalar mode silently.
- Required kernels (all zero heap allocations in hot path):
  - `MatVecQ8F32` (backbone & acoustic decode steps).
  - `MatMulQ8F32Transpose` (batched prompt prefill on Q8_0 weights; token-by-token prefill would miss TTFA ≤ 500 ms).
  - `MatVecF32` & cache-tiled `MatMulF32Transpose` (MOSS decoder/encoder batched stages, and prefill on BF16 weights).
  - `Conv1D` & `Conv2D` + `BatchNorm` (for CAM++ speaker encoder; only runs once per cloned clip).
  - Vectorized `Dot`, `Axpy`, `RMSNorm`, `LayerNorm`, `RoPE`, `FastExp` (vectorized degree-5 minimax polynomial replacing scalar `math.Exp` in softmax/SiLU/GELU), and causal sliding-window attention.
- Reusable bounded-spin goroutine pool (`SpinPool`) with configurable thread count (defaulting to physical/P-core friendly count, overridable via option/env).

#### 5.3 Pure-Go Vietnamese `sea-g2p` (`v0.13.1`) & Tokenizer
- Direct pure-Go port exclusively from upstream **`pnnbao97/sea-g2p` `v0.13.1`** (`src/{core/dict.rs,g2p/mod.rs,punc.rs,lang/vi/*,lang/en/top_words.rs}` — NOT `VieNeu-TTS-Rust`'s older `0.10.0` copy):
  - Pure-Go `SEAP` v1/v2 binary dictionary reader (~100 lines, `os.ReadFile` — zero `cgo`) loading `sea_g2p.bin` (48-byte header, NUL-terminated string pool, sorted binary-search `merged` and `common` tables) for Vietnamese + English code-switching lookups (`propagate_language`, `segment_oov`).
  - Dedicated regex boundary/lookaround helper layer (`reutil.go`) compensating for Go `regexp` (RE2) limitations: explicit Unicode word-boundary checks matching Rust `regex` `\w` (`unicode.IsLetter(r) || unicode.IsMark(r) || unicode.IsDigit(r) || r == '_'`, NOT `unicode.IsNumber` which erroneously treats superscripts/fractions like `'²'` and `'½'` in `"50m²"` as word runes, and never ASCII-only `\b` on Vietnamese words like `"độ ẩm 80"`) and left-to-right scanning wrappers for `sea-g2p`'s `fancy_regex` lookahead/lookbehind patterns.
  - Text cleanup, Unicode NFC normalization, punctuation handling (`punc.rs`), inline emotion cues (`[cười]`, `[hắng giọng]`, etc. mapped to model emotion token IDs `8..15`).
  - Vietnamese normalizers matching `v0.13.1`: numbers (`num2vi`, `num2en`, `numerical`), math (`math.rs`), dates & times (`datestime`), units (`units`), brands/abbreviations/currency/symbols (`misc`, `brands.tsv`), URLs/emails/technical tokens (`technical`), transliteration (`translit`), and word disambiguation using embedded `vi_bigrams` & `vi_top_syllables` tables (since 2027-01-02 from other sources than those of `sea-g2p`, see `NOTICE`).
  - Grapheme-to-phoneme conversion producing the exact phoneme string expected by `tokenizer.json` (419-token vocab).
- Pure-Go JSON tokenizer reader parsing `tokenizer.json` embedded inside the GGUF.

#### 5.4 VieNeu v3-Turbo Model (`Backbone` + `Acoustic Decoder`)
- Reads hyperparameters dynamically from embedded `config.json`:
  - Backbone: 12 Qwen3 layers (`hidden=768, inter=3072, heads=12, kv_heads=4, head_dim=64, rms_norm_eps=1e-6, rope_theta=10000, max_pos=1024`), per-head QK-RMSNorm, half-split RoPE, SwiGLU MLP, pre-allocated KV-cache.
  - Acoustic Decoder: `local_num_hidden_layers` (1 in v3-Turbo), `hidden=768, inter=2048, heads=8, head_dim=96`, learned `slot_pos_emb [17, 768]`, QK-RMSNorm, 17-step local KV-cache, `n_vq=16`, `audio_vocab_size=1024`, `audio_embeddings.0..15 [1024, 768]`.
  - Speaker conditioning: `xvec_proj` (`192 → 768` linear + activation + `768 → 768`).
- Prompt construction, reference audio code prefixing, style/emotion tokens, sampling (temperature, top-k, top-p, sliding-window repetition penalty, deterministic seed), EOS/max-frames stop conditions.
- **Mode split (decided by user):**
  - `Synthesize` (full-utterance offline): includes short-clip and max-length retry safeguards (matching `audio.cpp` offline mode) and feeds all frames to batched MOSS Decoder.
  - `SynthesizeStream` (true intra-sentence streaming): streams frames incrementally as soon as the first decode window is ready (target TTFA ≤ 500 ms); disables mid-sentence retries because initial audio has already been emitted.
- Per-frame cancellation check on `ctx.Done()`.

#### 5.5 MOSS-Audio-Tokenizer-Nano (Decoder + Encoder)
- Reads architecture dynamically from embedded `speech_tokenizer/config.json`:
  - `sampling_rate=48000, downsample_rate=3840 (80 ms/frame), number_channels=2, enable_channel_interleave=true, code_dim=768, quantizer_type="rlfq" (16 quantizers, codebook_size=1024, codebook_dim=8, rvq_dim=512)`.
  - **Decoder:** RLFQ dequantize → 4 Patch/Unpatch + Causal Transformer stages (`patch 4 → 4L d=256 ctx=10s → patch 2 → 2L ctx=8s → patch 2 → 2L ctx=6s → patch 2 → 4L ctx=4s → patch 240 → stereo 48 kHz → mono float32 mixdown`).
    - Supports both **full-utterance decode** (highest throughput) and **stateful streaming chunk decode** (maintains per-stage sliding causal KV-cache capped at each stage's `context_duration` so chunks emit continuously with low time-to-first-audio and no boundary clicks).
  - **Encoder (for voice cloning):** Symmetric 4-stage encoder (`48 kHz mono/stereo → leading/trailing silence trim + valley-cut to ≤ 8 s → patch 240 → 4L → patch 2 → 2L → patch 2 → 2L → patch 2 → 4L → patch 4 → RLFQ quantize`) producing `[T, 16]` discrete reference codes directly from user WAV audio.

#### 5.6 Pure-Go CAM++ Speaker Encoder (`speaker_encoder.onnx`)
- Minimal pure-Go protobuf reader extracting all 617 FP32 weight initializers directly from upstream `speaker_encoder.onnx` (no ONNX Runtime, no external conversion step, no extra generated model file format).
- Preprocessing matching `VieNeu-TTS-Rust` / `torchaudio.compliance.kaldi.fbank`:
  - Trim leading/trailing silence (`TrimSilence`), cap reference audio to 30 s, sinc-resample mono to 16 kHz.
  - 80-bin Kaldi log-mel filterbank (25 ms frame, 10 ms shift, pre-emphasis 0.97, Povey window, 20–8000 Hz, pure-Go radix-2 FFT).
  - Per-mel-bin utterance mean normalization.
- Pure-Go **CAM++ (`CAMPPlus`)** forward pass: 2D FCM residual blocks → 3 dense TDNN blocks with Context-Aware Masking (global mean + segment avg pool + 1×1 conv + sigmoid) → Transit layers → StatsPool (mean + std) → final linear projection → `[192]float32` speaker embedding.

#### 5.7 Audio Post-Processing, Public Go SDK, CLI & HTTP API
- **Audio:** pure-Go WAV read/write (48 kHz 16-bit PCM & 32-bit float), raw 48 kHz `s16le` mono PCM streaming, reference silence trimming (`TrimSilence` + `TrimRefAudio` valley-cut ≤ 8 s), crossfading & pause insertion between chunks, and pure-Go pitch-preserving speed scaling (`0.5×–2.0×`, WSOLA / TD-PICOLA) supporting both full-buffer mode and a **stateful streaming overlap-add processor** for `SynthesizeStream` (bypassed with zero overhead when `speed == 1.0`).
- **Go SDK (`vieneu`):**
  - `SIMDEnabled() bool` and `KernelBackend() string` expose whether the binary was built with `GOEXPERIMENT=simd`.
  - `Open(ctx, Options)` loads GGUF and `sea_g2p.bin` once (offline by default; `AutoDownload: true` opts into downloading missing assets; warns visibly on scalar builds unless `AllowScalar: true`; returns `ErrSIMDRequired` when `RequireSIMD: true` on a scalar build), exposes a thread-safe serialized synthesis queue so multiple goroutines can safely share one `Engine` (and cancel queued/running calls via `ctx`).
  - `Synthesize(ctx, Request) (*Audio, error)` — full-utterance synthesis with retry safeguards.
  - `SynthesizeStream(ctx, Request, func(Chunk) error) error` — true intra-sentence low-latency streaming synthesis (stateful MOSS KV-cache + streaming WSOLA when `speed != 1.0`).
  - `CloneVoice(ctx, refAudio) (*Voice, error)` (lazily loads `speaker_encoder.onnx` from local cache on first use) and `SaveVoice(name, voice)` / `DeleteVoice(name)` / `ListVoices()`.
  - `Download(ctx, DownloadOptions) error` — explicit pinned-manifest downloader with SHA-256 verification.
  - Voice switching happens per-request (zero model reload, ~1 ms overhead).
- **CLI (`cmd/vieneu`):** clean Go-idiomatic CLI (does not need 1-to-1 flag mirroring of `VieNeu-TTS-Rust`):
  - `vieneu speak` (text arg, stdin, or `.txt` file; `--voice`, `--ref-audio`, `--speed`, `--out`, `--format wav|pcm`, `--seed`, `--threads`, `--model`).
  - `vieneu stream` (intra-sentence streaming of raw 48 kHz `s16le` mono PCM directly to stdout).
  - `vieneu clone` (extracts and saves a named cloned voice from a WAV file into the local voice store).
  - `vieneu voices` (lists built-in and saved cloned voices).
  - `vieneu download` (pre-downloads and verifies GGUF, preset voices, `sea_g2p.bin`, and `speaker_encoder.onnx`).
  - `vieneu serve` (starts the pragmatic OpenAI-compatible 48 kHz HTTP server with a single preloaded GGUF).
- **HTTP API (`vieneu serve`):** pragmatic OpenAI-compatible 48 kHz contract:
  - `POST /v1/audio/speech` — JSON body (`model`, `input`, `voice`, `response_format`: `"wav"` | `"pcm"`, `speed`, plus optional `seed`, `ref_audio_base64`):
    - `model`: accepts aliases (`tts-1`, `tts-1-hd`, `vieneu-v3-turbo`, `vieneu-v3-turbo-q8`, `vieneu-v3-turbo-bf16`) routed to the server's preloaded GGUF.
    - `response_format: "wav"` (default): returns full buffered 48 kHz 16-bit mono WAV (`audio/wav`). Passing `stream: true` with `"wav"` returns `400 Bad Request` directing callers to `"pcm"` *(designer's call: avoids broken unknown-length WAV headers)*.
    - `response_format: "pcm"`: streams raw 48 kHz signed 16-bit little-endian mono PCM (`audio/pcm`) via HTTP chunked transfer encoding automatically (no SSE/base64 wrapper), cancelling generation immediately on `r.Context()` disconnect.
  - `POST /v1/voices/clone` — multipart WAV upload to register a reusable cloned voice *(designer's call: handy companion endpoint for the future web app and API callers)*.
  - `GET /v1/voices`, `GET /v1/models`, `GET /health`.
  - Every request must be for an IP address, `localhost`, `*.localhost`, the host in `--addr` or a name from `vieneu serve --allow-host NAME`, or have no `Host`; another `Host` gets `403` (protection against DNS rebinding).

## 6. Verification & Parity Plan

During development, the existing `.scratch/vieneu-app/engine/` (`audio.cpp` + `libsea_g2p`) and `VieNeu-TTS-Rust` / Python reference outputs act strictly as **external offline test oracles** (never imported or required by `vieneu-tts-go` builds):

1. **G2P parity test:** automated differential test porting the Vietnamese test corpus from upstream `pnnbao97/sea-g2p` `v0.13.1` (`tests/python/test_normalize.py`, `test_phonemize.py`, `test_punc_norm.py`, `test_math.py`, `test_bilingual_phonemize.py`, `test_vi_*.py`, `tests/vi_*.rs` + real Vietnamese novel excerpts — hundreds of cases covering Unicode word boundaries like `"độ ẩm 80"`, lookarounds, `"Đi đâu thế?"`, numbers, math, dates, units, brands, technical tokens, emotion tags, and En–Vi code-switching) against `libsea_g2p_rs.so` `v0.13.1`, requiring exact phoneme parity, except for the texts in `internal/g2p/testdata/improvements.tsv`, which are read otherwise on purpose.
2. **Kernel & zero-alloc tests:** unit tests checking `simd/archsimd` vs scalar parity (`maxAbs < 1e-5` / `cosine > 0.999999`), `testing.AllocsPerRun == 0` on hot GEMV/attention kernels, `GOEXPERIMENT=simd` without `GOAMD64=v3` falling back to scalar cleanly, and CI test execution across Linux x64, Linux ARM64, and macOS Apple Silicon (`.github/workflows/ci.yml`).
3. **CAM++ parity test:** run pure-Go Kaldi fbank + CAM++ on sample WAVs and compare 192-dim output against reference embeddings (`cosine >= 0.9999`).
4. **MOSS Encoder & Decoder parity tests:** verify pure-Go MOSS Decoder against reference audio from identical RVQ codes (`cosine >= 0.999`, streaming vs full-utterance continuity without boundary clicks), and verify MOSS Encoder round-trip codes + voice cloning audio similarity.
5. **Backbone + Acoustic parity test:** compare logits (`cosine >= 0.9999`) and greedy-decoded token frames for fixed seed/prompt against reference model output, plus an early full-pipeline audio + RTF/TTFA benchmark from pre-phonemized input before building G2P/cloning/server.
6. **End-to-end quality, concurrency & speed tests:** pure-Go tests (`CGO_ENABLED=0 GOAMD64=v3 GOEXPERIMENT=simd go test ./...` and scalar `CGO_ENABLED=0 go test ./...`), race-detector tests (`CGO_ENABLED=1 GOAMD64=v3 GOEXPERIMENT=simd go test -race ./...`, verifying zero `CgoFiles` in repo packages), cancellation latency test (`ctx` cancel stops generation in < 100 ms), voice-switch isolation test, and RTF / time-to-first-audio benchmark on i7-12700H.

## 7. Decisions Left to the Builder

The builder is free to choose:
- Internal Go package layout (`internal/...` boundaries and exported root package structure).
- Exact SIMD microkernel tiling dimensions (e.g., 4×8 vs 4×16 GEMM), fast-exp polynomial approximation, and streaming chunk window size (e.g., 8–16 frames vs 1 frame) to hit the RTF ≤ 0.50 target.
- CLI flag parsing implementation (stdlib `flag` vs lightweight subcommand helper) and `net/http.ServeMux` routing details.
- Text chunking max-character threshold (~200–256 chars), pause durations, and crossfade window length.
- Optional idle-unload timer for `vieneu serve` and exact cache directory layout.
- Clean removal of `moc0/`, `.github/workflows/moc0.yml`, `.github/workflows/nghe-mu.yml`, and old `onnxruntime_go` dependency in `go.mod`, plus adding `.github/workflows/ci.yml` and `/.scratch/` to `.gitignore` at the start of implementation.
