import base64,zlib,json,urllib.request,sys
def get(u):
    with urllib.request.urlopen(u,timeout=300) as r: return r.read()
def out(name,b):
    s=base64.b85encode(zlib.compress(b,9)).decode()
    for i in range(0,len(s),4000): print("DATA",name,i//4000,s[i:i+4000])
B="https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano/resolve/main/"
out("modeling.py",get(B+"modeling_moss_audio_tokenizer.py"))
O="OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX"
print("META",json.loads(get("https://huggingface.co/api/models/"+O))["sha"],json.loads(get("https://huggingface.co/api/models/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano"))["sha"])
for t in json.loads(get(f"https://huggingface.co/api/models/{O}/tree/main")): print("META",t["path"],t.get("size"))
out("codec_meta.json",get(f"https://huggingface.co/{O}/resolve/main/codec_browser_onnx_meta.json"))
R="b5daee790bf7f94da74232259b4d8388dd2b80a7"
out("xuan_vinh_ref_codes.txt",get(f"https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo/resolve/{R}/gguf/voices/xuan_vinh/ref_codes.txt"))
