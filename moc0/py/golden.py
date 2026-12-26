"""Chạy engine Python với temperature=0 rồi ghi đầu vào và token để Go so lại."""
import json, statistics, sys, time
import numpy as np, onnxruntime as ort
from vieneu import Vieneu
from vieneu._v3_turbo_engine.rep_history import RepetitionHistory
from vieneu_utils.phonemize_text import phonemize_text
from vieneu_utils.core_utils import max_expected_frames
from common import OUT, SENTENCES, peak_mb

RUNS = 3
d = OUT / "golden"
d.mkdir(parents=True, exist_ok=True)
t = time.time()
tts = Vieneu(mode="v3turbo", backend="onnx")
load = time.time() - t
e = tts.engine
e.text_emb.astype("<f4").tofile(d / "text_emb.f32")
e.audio_emb.astype("<f4").tofile(d / "audio_emb.f32")


def generate(prompt, anchor, limit):
    """Vòng lặp của infer(), tách riêng thời gian từng phần."""
    t0 = time.perf_counter()
    pre = e.sess_pre.run(None, {"inputs_embeds": prompt})
    k, v, h = list(pre[1:1 + e.L]), list(pre[1 + e.L:1 + 2 * e.L]), pre[0][:, -1]
    t1 = time.perf_counter()
    hist, frames = RepetitionHistory(e.n_vq, 64), []
    for i in range(limit):
        codes, eos = e._acoustic_frame(h, 0, 25, 0.95, 1.2, hist)
        frames.append(codes)
        if eos:
            break
        slot = np.array([[e.sgs, *codes]], np.int64)
        feed = {"inputs_embeds": e._embed_rows(slot, anchor),
                "position_ids": np.array([[prompt.shape[1] + i]], np.int64)}
        for j in range(e.L):
            feed[f"past_k_{j}"], feed[f"past_v_{j}"] = k[j], v[j]
        out = e.sess_dec.run(None, feed)
        h, k, v = out[0][:, 0], out[1:1 + e.L], out[1 + e.L:1 + 2 * e.L]
    t2 = time.perf_counter()
    wav = e._decode_codes(np.array(frames))
    return frames, wav, (t1 - t0, t2 - t1, time.perf_counter() - t2)


cases = []
for i in (1, 3, 10):
    s = SENTENCES[i - 1]
    p = tts.get_preset_voice(s["voice"])
    ph = phonemize_text(s["text"])
    anchor = e._speaker_anchor(p["speaker_emb"])
    prompt = e._embed_rows(e._build_rows(ph, p["codes"], e.default_style_id), anchor)
    limit = min(300, max_expected_frames(ph))
    runs = [generate(prompt, anchor, limit) for _ in range(RUNS)]
    assert all(r[0] == runs[0][0] for r in runs), "Python không lặp lại được chính nó"
    frames, wav = runs[0][0], runs[0][1]
    med = [statistics.median(r[2][j] for r in runs) for j in range(3)]
    prompt.astype("<f4").tofile(d / f"{i:02d}.prompt.f32")
    anchor.astype("<f4").tofile(d / f"{i:02d}.anchor.f32")
    wav.astype("<f4").tofile(d / f"{i:02d}.wav.f32")
    cases.append({"id": f"{i:02d}", "limit": limit, "frames": [list(map(int, f)) for f in frames]})
    print(f"{i:02d} prompt {prompt.shape[1]} token, {len(frames)}/{limit} frame: prefill {med[0] * 1e3:.0f} ms, "
          f"{med[1] * 1e3 / len(frames):.1f} ms/frame, codec {med[2] * 1e3:.0f} ms, "
          f"RTF {sum(med) / (len(wav) / 48000):.3f}", flush=True)

from huggingface_hub import hf_hub_download
import os
json.dump({
    "ort_lib": str(next(p for p in __import__("pathlib").Path(ort.__file__).parent.glob("capi/libonnxruntime*") if "providers" not in p.name)),
    "graphs": os.path.dirname(hf_hub_download("pnnbao-ump/VieNeu-TTS-v3-Turbo", "onnx_update/config.json")),
    "codec": os.path.dirname(hf_hub_download("OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX", "codec_browser_onnx_meta.json")),
    "threads": e.ort_intra_op_threads, "hidden": e.hidden, "n_vq": e.n_vq, "layers": e.L,
    "local_layers": e.L_loc, "local_heads": e.nH_loc, "sgs": e.sgs, "eos": e.eos_speech,
    "audio_pad": e.audio_pad, "cases": cases,
}, open(d / "golden.json", "w"))
print("text_emb", e.text_emb.shape, "audio_emb", e.audio_emb.shape)
print(f"onnxruntime {ort.__version__}, {e.ort_intra_op_threads} luồng, mở engine {load:.2f} s, RAM đỉnh {peak_mb():.0f} MB")
