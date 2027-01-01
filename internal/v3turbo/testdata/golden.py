"""Makes golden.json, the golden outputs of the tiny model: see README.md.

Follows the official package vieneu 3.9.2 (modeling_v3_turbo.py and
onnx_runtime_lite.py, Apache-2.0) in float64, with full attention masks.
"""
import json
import math
import os
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FRAMES = 30
TOKENS = 40
REF_FRAMES = 9
EPS = 1e-6


def mix(name, n):
    """n 32-bit integers that only depend on name; v3turbo_test.go has the same."""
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


class Weights:
    """The made-up tensors, exact in the type that they have in the model file."""

    def __init__(self, kind):
        self.kind = kind

    def __call__(self, name, *shape):
        n = math.prod(shape)
        if "norm" in name or name.startswith("xvec_proj.1"):  # BF16 in both files
            v = (mix(name, n) % 128 - 64) / 128
            return (v if name.endswith("bias") else 1 + v).reshape(shape)
        if self.kind == "q8" and len(shape) == 2:
            scale = (1 + mix(name + "#", n // 32) % 8) / 4096
            return ((mix(name, n) % 255 - 127).reshape(-1, 32) * scale[:, None]).reshape(shape)
        return ((mix(name, n) % 129 - 64) / 256).reshape(shape)


def rms_norm(x, w):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * w


def silu(x):
    return x / (1 + np.exp(-x))


def attention(q, k, v):  # [heads, time, dim]
    s = q @ k.transpose(0, 2, 1) / math.sqrt(q.shape[-1])
    s = np.where(np.tri(s.shape[1], dtype=bool), s, -np.inf)
    p = np.exp(s - s.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True) @ v


def rope(x, theta):
    d = x.shape[-1]
    a = np.arange(x.shape[1])[:, None] / theta ** (np.arange(0, d, 2) / d)
    x1, x2 = np.split(x, 2, -1)
    return np.concatenate([x1 * np.cos(a) - x2 * np.sin(a), x2 * np.cos(a) + x1 * np.sin(a)], -1)


class Model:
    def __init__(self, cfg, w):
        self.c, self.w = cfg, w
        h = cfg["hidden_size"]
        self.text = w("text_embeddings.weight", cfg["text_vocab_size"], h)
        self.audio = [w(f"audio_embeddings.{i}.weight", cfg["audio_vocab_size"], h) for i in range(16)]
        self.tensors = {}

    def t(self, name, *shape):
        if name not in self.tensors:
            self.tensors[name] = self.w(name, *shape)
        return self.tensors[name]

    def anchor(self, emb):
        h, s = self.c["hidden_size"], self.c["speaker_embedding_dim"]
        v = self.t("xvec_proj.0.weight", h, s) @ emb + self.t("xvec_proj.0.bias", h)
        v = (v - v.mean()) / np.sqrt(v.var() + 1e-5)
        return v * self.t("xvec_proj.1.weight", h) + self.t("xvec_proj.1.bias", h)

    def swiglu(self, x, gate, up, down, ff):
        h = x.shape[-1]
        return (silu(x @ self.t(gate, ff, h).T) * (x @ self.t(up, ff, h).T)) @ self.t(down, h, ff).T

    def backbone(self, x):
        c = self.c
        heads, kv, hd, h = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"], c["hidden_size"]
        n = len(x)
        for i in range(c["num_hidden_layers"]):
            p = f"semantic_backbone.layers.{i}."
            z = rms_norm(x, self.t(p + "input_layernorm.weight", h))

            def heads_of(name, count):
                y = z @ self.t(f"{p}self_attn.{name}.weight", count * hd, h).T
                return y.reshape(n, count, hd).transpose(1, 0, 2)

            q = rope(rms_norm(heads_of("q_proj", heads), self.t(p + "self_attn.q_norm.weight", hd)), c["rope_theta"])
            k = rope(rms_norm(heads_of("k_proj", kv), self.t(p + "self_attn.k_norm.weight", hd)), c["rope_theta"])
            a = attention(q, k.repeat(heads // kv, 0), heads_of("v_proj", kv).repeat(heads // kv, 0))
            x = x + a.transpose(1, 0, 2).reshape(n, -1) @ self.t(p + "self_attn.o_proj.weight", h, heads * hd).T
            z = rms_norm(x, self.t(p + "post_attention_layernorm.weight", h))
            x = x + self.swiglu(z, p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight", p + "mlp.down_proj.weight", c["intermediate_size"])
        return rms_norm(x, self.t("semantic_backbone.norm.weight", h))

    def acoustic(self, x):
        c = self.c
        heads, h = c["local_num_attention_heads"], c["hidden_size"]
        n, hd = len(x), h // heads
        x = x + self.t("acoustic_decoder.slot_pos_emb.weight", 17, h)[:n]
        for i in range(c["local_num_hidden_layers"]):
            p = f"acoustic_decoder.layers.{i}."
            z = rms_norm(x, self.t(p + "norm1.weight", h)) @ self.t(p + "attn.qkv.weight", 3 * h, h).T
            q, k, v = z.reshape(n, 3, heads, hd).transpose(1, 2, 0, 3)
            a = attention(rms_norm(q, self.t(p + "attn.q_norm.weight", hd)), rms_norm(k, self.t(p + "attn.k_norm.weight", hd)), v)
            x = x + a.transpose(1, 0, 2).reshape(n, h) @ self.t(p + "attn.o_proj.weight", h, h).T
            z = rms_norm(x, self.t(p + "norm2.weight", h))
            x = x + self.swiglu(z, p + "ff_gate.weight", p + "ff_up.weight", p + "ff_down.weight", c["local_intermediate_size"])
        return rms_norm(x, self.t("acoustic_decoder.norm.weight", h))

    def row(self, token, codes=None):
        r = self.text[token]
        if codes is not None:
            r = r + sum(self.audio[j][codes[j]] for j in range(16))
        return r

    def generate(self, tokens, ref, emb, penalty, window=12):
        """Greedy frames, the first logits and the closest call between two codes."""
        c, anchor = self.c, self.anchor(emb)
        start = self.row(c["speech_generation_start_token_id"])
        ids = [c["default_style_token_id"], c["text_prompt_start_token_id"], *tokens, c["text_prompt_end_token_id"]]
        rows = [self.row(t) + anchor for t in ids] + [self.row(c["audio_ref_slot_token_id"], f) + anchor for f in ref]
        frames, first, margin = [], None, np.inf
        while len(frames) < FRAMES:
            x = [self.backbone(np.array(rows))[-1], start]
            codes, out = [], self.acoustic(np.array(x))
            text, out = self.text @ out[0], out[1]
            for j in range(16):
                logits = self.audio[j] @ out
                if first is None:
                    first = text, logits.copy()
                for code in {f[j] for f in frames[-window:]}:
                    logits[code] = logits[code] * penalty if logits[code] < 0 else logits[code] / penalty
                two = np.sort(logits)[-2:]
                margin = min(margin, two[1] - two[0])
                codes.append(int(logits.argmax()))
                if j < 15:
                    x.append(self.audio[j][codes[j]])
                    out = self.acoustic(np.array(x))[-1]
            frames.append(codes)
            if text.argmax() == c["speech_generation_end_token_id"]:
                break
            rows.append(self.row(c["speech_generation_start_token_id"], codes) + anchor)
        return frames, first, margin


def main():
    cfg = json.load(open(f"{HERE}/tiny_config.json"))
    tokens = (44 + mix("tokens", TOKENS) % 375).tolist()
    ref = (mix("codes", 16 * REF_FRAMES) % cfg["audio_vocab_size"]).reshape(-1, 16).tolist()
    emb = (mix("speaker23", cfg["speaker_embedding_dim"]) % 129 - 64) / 64
    golden = {}
    for kind in ("q8", "bf16"):
        m = Model(cfg, Weights(kind))
        frames, first, m1 = m.generate(tokens, ref, emb, 1)
        penalized, _, m2 = m.generate(tokens, ref, emb, 1.3)
        print(kind, len(frames), len(penalized), "frames, closest call", min(m1, m2), "logits up to", abs(first[0]).max(), abs(first[1]).max(),
              len({tuple(f) for f in frames}), len({tuple(f) for f in penalized}), "different frames")
        assert min(m1, m2) > 3e-4, "a code is too close a call for float32"
        golden[kind] = {"semantic": [round(x, 6) for x in first[0]], "slot0": [round(x, 6) for x in first[1]],
                        "frames": frames, "penalized": penalized}
    with open(f"{HERE}/golden.json", "w") as f:
        json.dump(golden, f, separators=(",", ":"))


main()
