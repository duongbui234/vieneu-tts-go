# Golden outputs of a tiny codec

These files pin `internal/moss` to an independent implementation, without the
real model. All values are little-endian.

| File | Content |
|---|---|
| `tiny_config.json` | config of the tiny codec, with the real one's keys |
| `golden.py` | makes the files below: `python3 golden.py`, needs NumPy only |
| `decode.f32` | mono audio of 45 frames of pseudo-random codes, 32-bit float |
| `encode.u8` | codes of 535 pseudo-random samples, 45 frames of 16 bytes |

`golden.py` follows `modeling_moss_audio_tokenizer.py` of
https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano (Apache-2.0,
commit `6aa02b0`) in float64, without streaming and with full attention masks.
The weights, codes and samples come from a hash of their names and indexes,
which `moss_test.go` computes too, so they are not stored. The context windows
are 7 and 5 tokens, far shorter than the input.
