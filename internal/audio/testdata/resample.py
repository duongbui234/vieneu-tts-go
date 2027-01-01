"""Makes resample_<rate>_16k.f32 with soxr: see README.md."""
import os

import numpy as np
import soxr

HERE = os.path.dirname(os.path.abspath(__file__))

for rate in 24000, 44100, 48000:
    # audio_test.go has the same sweep: 0.2 s from 0 to 10 kHz.
    t = np.arange(rate // 5) / rate
    x = (0.5 * np.sin(2 * np.pi * 25000 * t * t)).astype(np.float32)
    y = soxr.resample(x, rate, 16000, quality="HQ")
    y.astype("<f4").tofile(os.path.join(HERE, f"resample_{rate}_16k.f32"))
