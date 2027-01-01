"""Scores clones with the official encoder, and clones with the official package for comparison."""
import sys, os, glob, numpy as np, soundfile as sf
from vieneu._v3_turbo_engine.speaker.onnx_extractor import OnnxSpeakerEncoder
model, out, official = sys.argv[1:4]
enc = OnnxSpeakerEncoder.from_pretrained(model)
cos = lambda a, b: float(np.dot(a, b)/np.linalg.norm(a)/np.linalg.norm(b))
def emb(p): x, sr = sf.read(p, dtype="float32"); return enc.embed(x if x.ndim == 1 else x.mean(1), sr)
text = "Đây là giọng nói vừa được tạo ra từ một đoạn ghi âm ngắn, hy vọng bạn nghe thấy giống với người thật."
refs = sorted(glob.glob(out + "/clone-*-ref.wav"))
for r in refs: print("RESULT official encoder, Go clone", os.path.basename(r), "%.3f" % cos(emb(r), emb(r.replace("-ref", "-speech"))))
if official == "1":
    from vieneu import Vieneu
    tts = Vieneu(mode="v3turbo"); print("RESULT official engine", type(tts.engine).__name__)
    for r in refs:
        for denoise in (False, True):
            c = []
            for _ in range(1):
                w = tts.infer(text, ref_audio=r, denoise=denoise, apply_watermark=False); p = r.replace("-ref", "-official"); sf.write(p, w, 48000); c.append(cos(emb(r), emb(p)))
            print("RESULT official clone denoise=%s" % denoise, os.path.basename(r), " ".join("%.3f" % x for x in c), "%.2f s" % (len(w)/48000))
