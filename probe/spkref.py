import sys, os, glob, numpy as np, soundfile as sf, soxr, time, resource
from vieneu._v3_turbo_engine.speaker.onnx_extractor import OnnxSpeakerEncoder
from vieneu._v3_turbo_engine.speaker.fbank import extract_speaker_fbank
model, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
enc = OnnxSpeakerEncoder.from_pretrained(model)
def ours(x, sr):                     # the repo's TrimSilence
    w = max(1, sr//100); n = len(x)//w
    loud = np.flatnonzero(np.abs(x[:n*w].reshape(n, w)).mean(1) > 0.005623413)
    return x[max(0, loud[0]*w-w):min(len(x), (loud[-1]+1)*w+w)]
def librosa(x, db=30):               # librosa.effects.trim, as upstream calls it
    y = np.pad(x, 1024); r = np.array([np.sqrt(np.mean(y[i:i+2048].astype(np.float64)**2)) for i in range(0, len(y)-2047, 512)])
    p = 20*np.log10(np.maximum(1e-5, r)) - 20*np.log10(max(1e-5, r.max()))
    k = np.flatnonzero(p > -db); return x[k[0]*512:min(len(x), (k[-1]+1)*512)]
cos = lambda a, b: float(np.dot(a, b)/np.linalg.norm(a)/np.linalg.norm(b))
clips = {}
for f in sorted(sum((glob.glob(a) for a in sys.argv[3:]), [])):
    x, sr = sf.read(f, dtype="float32")
    if x.ndim > 1: x = x.mean(1)
    if sr != 24000: print("other rate", f, sr)
    clips["v%02d" % len(clips)] = (x, sr); print("CLIP v%02d %s %d %.2fs" % (len(clips)-1, os.path.basename(f), sr, len(x)/sr))
a = [c for c, sr in clips.values() if sr == clips["v00"][1]]; sr0 = clips["v00"][1]
clips["long35"] = (np.tile(np.concatenate(a), 9)[:sr0*35], sr0)
clips["seg8"] = (np.concatenate(a)[:sr0*8], sr0)
for r in (16000, 44100, 48000): clips["v00_%d" % r] = (soxr.resample(clips["v00"][0], sr0, r).astype(np.float32), r)
embs = {}
for n, (x, sr) in clips.items():
    sf.write(f"{out}/{n}.wav", x, sr, subtype="FLOAT")
    x = np.clip(x, -1, 1)
    t = ours(x, sr)[:30*sr]; feat = extract_speaker_fbank(t, sample_rate=sr)
    t0 = time.time(); net = enc.embed_fbank(feat); dt = time.time()-t0; e = enc.embed(t, sr); embs[n] = e
    feat.astype("<f4").tofile(f"{out}/{n}.feat.f32"); net.astype("<f4").tofile(f"{out}/{n}.net.f32"); e.astype("<f4").tofile(f"{out}/{n}.emb.f32")
    print("REF %s %d Hz %.2fs T=%d norm %.3f ort %.0f ms | no trim vs ours %.7f, librosa trim vs ours %.7f" % (n, sr, len(t)/sr, len(feat), np.linalg.norm(e), dt*1e3, cos(enc.embed(x, sr), e), cos(enc.embed(librosa(x), sr), e)))
v = [k for k in embs if len(k) == 3]
m = np.array([[cos(embs[i], embs[j]) for j in v] for i in v]); print("REF between different voices: max cosine %.3f mean %.3f" % (m[~np.eye(len(v), dtype=bool)].max(), m[~np.eye(len(v), dtype=bool)].mean()))
print("REF rss MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
