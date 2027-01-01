# Golden outputs of a tiny model, and references of the real one

These files pin `internal/v3turbo` to independent implementations, without the
real model.

| File | Content |
|---|---|
| `tiny_config.json` | config of the tiny model, with the real one's keys |
| `golden.py` | makes `golden.json`: `python3 golden.py`, needs NumPy only |
| `golden.json` | for the tiny model in Q8_0 and in BF16: the first logits, and 30 greedy frames without a penalty and with one of 1.3 for the last 12 frames |
| `tokenizer.json` | the real tokenizer, which the GGUF files embed |
| `tokenizer_cases.json` | texts with their tokens by `tokenizers` 0.23.3, all in NFC |
| `short_q8.json` | the same as `golden.json` for the real Q8_0 model and one sentence of the voice `xuan_vinh`, with a penalty of 1.2 for 64 frames; the logits have 6 digits |

`golden.py` follows the official package `vieneu` 3.9.2 (Apache-2.0),
`modeling_v3_turbo.py` and `onnx_runtime_lite.py`, in float64, without caches and
with full attention masks. The weights and the prompt come from a hash of their
names and indexes, which `v3turbo_test.go` computes too, so they are not stored.

`short_q8.json` comes from the same formulas on the dequantized weights of
`vieneu-v3-turbo-q8_0.gguf` (SHA-256 `a60569e5…`). On the weights of the official
ONNX export, their hidden states equal those of its backbone to 7e-7.

`tokenizer.json` is from https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo
(commit `b5daee7`), by Pham Nguyen Ngoc Bao, Apache-2.0.
