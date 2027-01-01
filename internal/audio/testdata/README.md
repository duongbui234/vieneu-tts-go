# Reference outputs of soxr and VieNeu-TTS-Rust

These files pin `internal/audio` to the code it follows, without needing Python
or Rust. All are raw, little-endian and mono; `.s16` is 16-bit integer (divide
by 32768) and `.f32` is 32-bit float.

## soxr

`resample_<rate>_16k.f32` is a sweep from 0 to 10 kHz at 24, 44.1 and 48 kHz,
converted to 16 kHz by soxr at its HQ setting, as upstream does it. `python3
resample.py` makes them; it was run with the Python package soxr 1.2.0 (libsoxr
0.1.3-28-g88eeb1a) and NumPy 2.5.3.

## VieNeu-TTS-Rust

`voice_24k.s16` is the input: 1 s at 24 kHz, made by a script out of harmonics
and noise, not a recording. It has silence at both ends, a low rising tone, a
closure with a plosive burst, a falling tone, a fricative, a short pause and a
high tone. The script is not kept, so the file cannot be made again, only used.

The other files come from functions of
https://github.com/vuisme/VieNeu-TTS-Rust (Apache-2.0) at commit `b2fbe1b`,
copied unchanged into a small command-line program. Only the FFT of
`kaldi_fbank` was replaced, by a plain float64 DFT.

| File | Made by |
|---|---|
| `fbank.f32` | `kaldi_fbank(x[..16000], 80, Povey)`, taking the samples as 16 kHz, then the mean normalisation of `OnnxSpeakerEncoder::embed` |
| `wsola_<speed>.s16` | `time_stretch_wsola(x, 24000, speed)`, rounded to 16 bits |
| `valley_speech_tail.f32` | last 1680 samples of `trim_long_reference_at_valley(y, 24000, 3.2, 5.5, 8.0)`, where `y` is `x` repeated 12 times without its outer silence (`edge_silence` less 10 ms) |
| `valley_pause_tail.f32` | the same with 0.3 s of zeros after the fifth copy |

`edge_silence(x, 24000)` gives 1440 and 1680 samples, which the test has as
constants, like the lengths of the two cuts.
