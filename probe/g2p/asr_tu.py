"""Listens to what TestProbeTu has said and prints the texts."""
import glob, json, os, sys, wave
import numpy as np, sherpa_onnx

out, models = sys.argv[1:3]
jobs = json.load(open("probe/g2p/tu.json"))
z = glob.glob(models + "/sherpa-onnx-zipformer-vi*")[0]
one = lambda p: sorted(glob.glob(z + "/" + p))[0]
vi = sherpa_onnx.OfflineRecognizer.from_transducer(encoder=one("encoder*[0-9].onnx") if glob.glob(z + "/encoder*[0-9].onnx") else one("encoder*.onnx"), decoder=one("decoder*.onnx"), joiner=one("joiner*.onnx"), tokens=z + "/tokens.txt", num_threads=4)
for f in sorted(glob.glob(out + "/*.wav")):
    i, voice = os.path.basename(f)[:-4].split("__")
    with wave.open(f) as r:
        x = np.frombuffer(r.readframes(r.getnframes()), np.int16).astype(np.float32) / 32768
        rate = r.getframerate()
    s = vi.create_stream()
    s.accept_waveform(rate, x)
    vi.decode_stream(s)
    print("TU", jobs[int(i)]["id"], voice, "%.2f" % (len(x) / rate), "|", s.result.text.strip())
