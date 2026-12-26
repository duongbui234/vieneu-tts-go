"""Ghép bộ nghe mù: mỗi câu một bản VieNeu-TTS và một bản Supertonic 3, tên file A/B được xáo.

Đáp án chỉ ghi vào out/dap-an, không in ra log.
"""
import json, secrets, sys, time
from pathlib import Path
import numpy as np, sherpa_onnx, soundfile as sf, soxr
from common import OUT, SENTENCES

SR = 44100
LUFS = -20.0
model = Path(sys.argv[1])


def supertonic():
    """Tham số lấy theo ví dụ Go của sherpa-onnx: 8 bước, tốc độ 1.25."""
    f = lambda n: str(model / n)
    tts = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
        supertonic=sherpa_onnx.OfflineTtsSupertonicModelConfig(
            duration_predictor=f("duration_predictor.int8.onnx"), text_encoder=f("text_encoder.int8.onnx"),
            vector_estimator=f("vector_estimator.int8.onnx"), vocoder=f("vocoder.int8.onnx"),
            tts_json=f("tts.json"), unicode_indexer=f("unicode_indexer.bin"), voice_style=f("voice.bin")),
        num_threads=2, provider="cpu")))
    for i, s in enumerate(SENTENCES):
        c = sherpa_onnx.GenerationConfig()
        c.sid = i // 2 + 5 * (i % 2)  # câu lẻ giọng nữ 0-4, câu chẵn giọng nam 5-9
        c.num_steps, c.speed = 8, 1.25
        c.extra["lang"] = "vi"
        a = tts.generate(s["text"], c)
        yield np.array(a.samples, np.float32), a.sample_rate


def loudness(y):
    """Độ lớn theo ITU-R BS.1770, tính bộ lọc K trong miền tần số."""
    f = np.fft.rfftfreq(len(y), 1 / SR)
    z = np.exp(-2j * np.pi * f / 48000)
    k = (1.53512485958697 - 2.69169618940638 * z + 1.19839281085285 * z**2) / (1 - 1.69065929318241 * z + 0.73248077421585 * z**2)
    k *= (1 - 2 * z + z**2) / (1 - 1.99004745483398 * z + 0.99007225036621 * z**2)
    x = np.fft.irfft(np.fft.rfft(y) * k, len(y))
    n, h = int(0.4 * SR), int(0.1 * SR)
    p = np.array([np.mean(x[i:i + n] ** 2) for i in range(0, len(x) - n, h)])
    lu = lambda v: -0.691 + 10 * np.log10(v)
    p = p[lu(p + 1e-12) > -70]
    return lu(p[lu(p) > lu(p.mean()) - 10].mean())


def prepare(y, sr):
    """Cùng tần số mẫu, cùng khoảng lặng hai đầu, cùng độ lớn."""
    if sr != SR:
        y = soxr.resample(y, sr, SR)
    n = SR // 100
    e = np.sqrt((y[:len(y) // n * n].reshape(-1, n) ** 2).mean(1))
    on = np.flatnonzero(e > e.max() * 0.01)
    y = y[max(0, on[0] - 10) * n:(on[-1] + 25) * n].astype(np.float64)
    fade = np.linspace(0, 1, n)
    y[:n] *= fade
    y[-n:] *= fade[::-1]
    y = np.pad(y, int(0.15 * SR))
    y *= 10 ** ((LUFS - loudness(y)) / 20)
    # Chỉ nén phần đỉnh vượt 0,7 để không bị vỡ tiếng.
    a = np.abs(y)
    return np.where(a > 0.7, np.sign(y) * (0.7 + 0.2 * np.tanh((a - 0.7) / 0.2)), y)


blind, keys = OUT / "nghe-mu", OUT / "dap-an"
blind.mkdir(parents=True, exist_ok=True)
keys.mkdir(parents=True, exist_ok=True)
swap = [False] * 5 + [True] * 5
secrets.SystemRandom().shuffle(swap)
answer = []
for i, (s, other) in enumerate(zip(SENTENCES, supertonic()), 1):
    pair = [("VieNeu-TTS", sf.read(OUT / f"wav/{i:02d}.wav", dtype="float32")), ("Supertonic 3", other)]
    if swap[i - 1]:
        pair.reverse()
    levels = []
    for label, (name, (y, sr)) in zip("AB", pair):
        p = blind / f"{i:02d}-{label}.mp3"
        sf.write(p, prepare(y, sr), SR, format="MP3", subtype="MPEG_LAYER_III", bitrate_mode="CONSTANT", compression_level=0.3)
        back, rate = sf.read(p)
        assert rate == SR and len(back) > SR and np.abs(back).max() < 1.0
        levels.append(loudness(back))
        answer.append(f"{i:02d}-{label}: {name}")
    print(f"câu {i:02d}: hai file giải mã lại được, độ lớn lệch nhau {abs(levels[0] - levels[1]):.1f} dB")

(blind / "00-cau.txt").write_text(
    "Audio do máy tạo. Mỗi câu có bản A và bản B. Nghe cả hai rồi ghi bản hay hơn, ví dụ: 1A 2B 3= (dấu = là ngang nhau).\n\n"
    + "\n\n".join(f"{i}. {s['text']}" for i, s in enumerate(SENTENCES, 1)) + "\n", encoding="utf-8-sig")
(keys / "dap-an.txt").write_text("\n".join(answer) + "\n", encoding="utf-8-sig")
