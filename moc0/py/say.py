"""Bản Python gốc đọc 10 câu với tham số mặc định. Mỗi câu một lần, không chọn lại."""
import time
import numpy as np, soundfile as sf
from vieneu import Vieneu
from common import OUT, SENTENCES, peak_mb

d = OUT / "wav"
d.mkdir(parents=True, exist_ok=True)
t = time.time()
tts = Vieneu(mode="v3turbo", backend="onnx")
print(f"mở engine {time.time() - t:.2f} s, {tts.engine.ort_intra_op_threads} luồng")
spent = audio = 0.0
for i, s in enumerate(SENTENCES, 1):
    np.random.seed(2026 + i)
    t = time.time()
    wav = tts.infer(s["text"], voice=s["voice"], apply_watermark=False)
    dt = time.time() - t
    spent, audio = spent + dt, audio + len(wav) / 48000
    sf.write(d / f"{i:02d}.wav", wav, 48000, subtype="PCM_16")
    print(f"{i:02d} {len(wav) / 48000:5.2f} s audio, {dt:5.2f} s chạy", flush=True)
print(f"RTF {spent / audio:.3f}, RAM đỉnh {peak_mb():.0f} MB")
