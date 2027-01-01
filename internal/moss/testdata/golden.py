"""Makes the golden outputs of the tiny codec: see README.md.

Follows the non-streaming path of modeling_moss_audio_tokenizer.py (OpenMOSS,
Apache-2.0) step by step, in float64 and with full attention masks. Arrays are
(channels, time) where the original has (batch, channels, time).
"""
import json
import math
import os
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FRAMES = 45
SAMPLES = FRAMES * 12 - 5


def mix(name, n):
    """n 32-bit integers that only depend on name; moss_test.go has the same."""
    m = 0xFFFFFFFF
    out = []
    for i in range(n):
        x = (zlib.crc32(name.encode()) + i * 2654435761) & m
        x ^= x >> 16
        x = x * 2246822507 & m
        x ^= x >> 13
        x = x * 3266489909 & m
        out.append(x ^ x >> 16)
    return np.array(out, np.int64)


def fraction(name, n):
    return (mix(name, n) % 2048 - 1024) / 1024


def tensor(name, *shape):
    """The value of a tensor of the tiny codec, exact in F16 or F32."""
    v = fraction(name, math.prod(shape)).reshape(shape)
    if name.endswith("original0"):  # the weight norm's magnitudes
        return 1 + v / 4
    if ".norm" in name and name.endswith("weight"):
        return 1 + v / 2
    if name.endswith("scale"):
        return 0.5 + v / 4
    if name.endswith("codebook.weight"):
        return v
    return v / 2


def linear(x, name, out):
    return x @ tensor(name + ".weight", out, x.shape[-1]).T


def layer_norm(x, name):
    mean = x.mean(-1, keepdims=True)
    var = ((x - mean) ** 2).mean(-1, keepdims=True)
    n = x.shape[-1]
    return (x - mean) / np.sqrt(var + 1e-5) * tensor(name + ".weight", n) + tensor(name + ".bias", n)


def rope(x, max_period):  # (heads, time, dim)
    d = x.shape[-1]
    freqs = np.exp(np.arange(d // 2) * (-math.log(max_period) * 2 / d))
    angle = np.arange(x.shape[1])[:, None] * freqs
    re, im = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = re * np.cos(angle) - im * np.sin(angle)
    out[..., 1::2] = re * np.sin(angle) + im * np.cos(angle)
    return out


def attention(x, name, heads, context, max_period):
    t, d = x.shape
    qkv = linear(x, name + ".in_proj", 3 * d).reshape(t, 3, heads, d // heads).transpose(1, 2, 0, 3)
    q, k, v = rope(qkv[0], max_period), rope(qkv[1], max_period), qkv[2]
    delta = np.arange(t)[:, None] - np.arange(t)[None, :]
    mask = (delta >= 0) & (delta < context)
    scores = np.where(mask, q @ k.transpose(0, 2, 1) / math.sqrt(d // heads), -np.inf)
    p = np.exp(scores - scores.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    return linear((p @ v).transpose(1, 0, 2).reshape(t, d), name + ".out_proj", d)


def gelu(x):
    return x * 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))


def transformer(x, name, cfg, rate):
    context = round(rate * cfg["context_duration"])
    d = cfg["d_model"]
    x = linear(x.T, name + ".input_proj", d)
    assert x.shape[0] > 2 * context, "too short to test the window"
    for i in range(cfg["num_layers"]):
        p = f"{name}.transformer.layers.{i}"
        h = attention(layer_norm(x, p + ".norm1"), p + ".self_attn", cfg["num_heads"], context, cfg["max_period"])
        x = x + tensor(p + ".layer_scale_1.scale", d) * h
        h = gelu(linear(layer_norm(x, p + ".norm2"), p + ".ffn.0", cfg["dim_feedforward"]))
        x = x + tensor(p + ".layer_scale_2.scale", d) * linear(h, p + ".ffn.2", d)
    return linear(x, name + ".output_proj", cfg["output_dimension"]).T


def patch(x, h):
    d = x.shape[0]
    return x.reshape(d, -1, h).transpose(0, 2, 1).reshape(d * h, -1)


def unpatch(x, h):
    dh, l = x.shape
    return x.reshape(dh // h, h, l).transpose(0, 2, 1).reshape(dh // h, l * h)


def wn_conv(x, name, out):
    g = tensor(name + ".parametrizations.weight.original0", out, 1)
    v = tensor(name + ".parametrizations.weight.original1", out, x.shape[0])
    w = g * v / np.sqrt((v**2).sum(1, keepdims=True))
    return w @ x + tensor(name + ".bias", out)[:, None]


def normalize(x):
    return x / np.maximum(np.sqrt((x**2).sum(1, keepdims=True)), 1e-12)


def main():
    cfg = json.load(open(f"{HERE}/tiny_config.json"))
    qc = cfg["quantizer_kwargs"]
    books = [tensor(f"quantizer.quantizers.{i}.codebook.weight", qc["codebook_size"], qc["codebook_dim"]) for i in range(16)]

    codes = (mix("codes", FRAMES * 16) % qc["codebook_size"]).reshape(FRAMES, 16)
    emb = 0
    for i in range(16):
        emb = emb + wn_conv(books[i][codes[:, i]].T, f"quantizer.quantizers.{i}.out_proj", qc["rvq_dim"])
    x = wn_conv(emb, "quantizer.output_proj", qc["output_dim"])
    rate = cfg["sampling_rate"] / cfg["downsample_rate"]
    for i, m in enumerate(cfg["decoder_kwargs"]):
        if m["module_type"] == "Transformer":
            x = transformer(x, f"decoder.{i}", m, rate)
        else:
            x = unpatch(x, m["patch_size"])
            rate *= m["patch_size"]
    audio = x.reshape(-1, 2).mean(1)
    assert len(audio) == FRAMES * 12
    audio.astype("<f4").tofile(f"{HERE}/decode.f32")
    print("decode: peak", abs(audio).max(), "rms", audio.std())

    mono = np.concatenate([fraction("audio", SAMPLES) / 2, np.zeros(FRAMES * 12 - SAMPLES)])
    x = np.stack([mono, mono]).T.reshape(1, -1)
    rate = cfg["sampling_rate"] * 2
    for i, m in enumerate(cfg["encoder_kwargs"]):
        if m["module_type"] == "Transformer":
            x = transformer(x, f"encoder.{i}", m, rate)
        else:
            x = patch(x, m["patch_size"])
            rate /= m["patch_size"]
    residual = wn_conv(x, "quantizer.input_proj", qc["rvq_dim"])
    out, margin = np.empty((FRAMES, 16), np.uint8), np.inf
    for i in range(16):
        e = normalize(wn_conv(residual, f"quantizer.quantizers.{i}.in_proj", qc["codebook_dim"]).T)
        dist = ((e[:, None] - normalize(books[i])[None]) ** 2).sum(-1)
        out[:, i] = dist.argmin(1)
        two = np.sort(dist, 1)
        margin = min(margin, (two[:, 1] - two[:, 0]).min())
        residual = residual - wn_conv(books[i][out[:, i]].T, f"quantizer.quantizers.{i}.out_proj", qc["rvq_dim"])
    assert margin > 1e-4, "a code is too close a call for float32"
    out.tofile(f"{HERE}/encode.u8")
    print("encode:", [len(set(out[:, i])) for i in range(16)], "different codes per codebook, closest call", margin)


main()
