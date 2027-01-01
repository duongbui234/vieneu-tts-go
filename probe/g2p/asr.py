"""Listens to what TestProbeAB has said, with speech recognizers, and counts wrong words."""
import collections, glob, json, os, re, sys, wave
import numpy as np, sherpa_onnx

out, models = sys.argv[1:3]
jobs = {j["id"]: j for j in json.load(open("probe/g2p/ab.json"))}
w = glob.glob(models + "/sherpa-onnx-whisper-small.en")[0]
en = sherpa_onnx.OfflineRecognizer.from_whisper(encoder=w + "/small.en-encoder.int8.onnx", decoder=w + "/small.en-decoder.int8.onnx", tokens=w + "/small.en-tokens.txt", language="en", num_threads=4)
z = glob.glob(models + "/sherpa-onnx-zipformer-vi*")[0]
one = lambda p: sorted(glob.glob(z + "/" + p))[0]
vi = sherpa_onnx.OfflineRecognizer.from_transducer(encoder=one("encoder*[0-9].onnx") if glob.glob(z + "/encoder*[0-9].onnx") else one("encoder*.onnx"), decoder=one("decoder*.onnx"), joiner=one("joiner*.onnx"), tokens=z + "/tokens.txt", num_threads=4)


def words(s):
    return re.findall(r"[\w']+", s.lower())


def wrong(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p = d[:]
        d[0] = i
        for j, y in enumerate(b, 1):
            d[j] = min(p[j] + 1, d[j - 1] + 1, p[j - 1] + (x != y))
    return d[-1]


tot = collections.defaultdict(lambda: [0, 0, 0, 0.0])
for f in sorted(glob.glob(out + "/*.wav")):
    id, voice, seed = os.path.basename(f)[:-4].split("__")
    with wave.open(f) as r:
        x = np.frombuffer(r.readframes(r.getnframes()), np.int16).astype(np.float32) / 32768
        rate = r.getframerate()
    rec = en if id.startswith("en") else vi
    s = rec.create_stream()
    s.accept_waveform(rate, x)
    rec.decode_stream(s)
    said = s.result.text.strip()
    ref = jobs[id]["text"]
    e = wrong(words(ref), words(said))
    t = tot[id[:2] + " " + id.split("-")[1]]
    t[0] += e; t[1] += len(words(ref)); t[2] += e == 0; t[3] += len(x) / rate
    print("HEARD", id, voice, seed, "%.1fs" % (len(x) / rate), e, "|", said)
for k, t in sorted(tot.items()):
    print("TOTAL", k, "wrong words %d of %d = %.1f%%" % (t[0], t[1], 100 * t[0] / t[1]), "whole sentences right", t[2], "seconds %.0f" % t[3])
