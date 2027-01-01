import sys,numpy as np,soundfile as sf
from huggingface_hub import hf_hub_download
from vieneu._v3_turbo_engine.speaker import OnnxSpeakerEncoder
import os; p=hf_hub_download("pnnbao-ump/VieNeu-TTS-v3-Turbo","speaker_encoder.onnx",revision="b5daee790bf7f94da74232259b4d8388dd2b80a7")
e=OnnxSpeakerEncoder.from_pretrained(os.path.dirname(p),filename="speaker_encoder.onnx",device="cpu"); w,sr=sf.read(sys.argv[1],dtype="float32"); v=e.embed(w,sr)
for n in ("xuan_vinh","doan_trang","thien_tam_duc"):
    r=np.array(open(f"{sys.argv[2]}/voices/{n}/speaker.emb.txt").read().replace(","," ").split(),"f4"); print("REF speaker similarity",n,"%.3f"%float(v@r/np.linalg.norm(v)/np.linalg.norm(r)))
