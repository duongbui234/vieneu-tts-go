"""Tải model VieNeu-TTS v3 Turbo và codec MOSS, in kích thước và SHA-256."""
import hashlib, os, time
from huggingface_hub import HfApi, hf_hub_download

V3 = "pnnbao-ump/VieNeu-TTS-v3-Turbo"
CODEC = "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX"
FILES = [(V3, "onnx_update/" + f) for f in (
    "vieneu_prefill.onnx", "vieneu_decode_step.onnx", "vieneu_acoustic_cached.onnx",
    "vieneu_backbone_shared.data", "vieneu_v3_heads.npz", "config.json", "tokenizer.json")]
FILES += [(CODEC, f) for f in (
    "moss_audio_tokenizer_decode_full.onnx", "moss_audio_tokenizer_decode_shared.data",
    "moss_audio_tokenizer_decode_step.onnx", "codec_browser_onnx_meta.json",
    "moss_audio_tokenizer_encode.onnx", "moss_audio_tokenizer_encode.data")]

for r in (V3, CODEC):
    print("revision", r, HfApi().model_info(r).sha)
total, t0 = 0, time.time()
for repo, name in FILES:
    p = hf_hub_download(repo, name)
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    n = os.path.getsize(p)
    total += n
    print(f"{n:>12} {h.hexdigest()} {name}", flush=True)
print(f"tổng {total / 1e6:.1f} MB, {time.time() - t0:.0f} giây")
