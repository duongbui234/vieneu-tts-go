import json,re,struct,urllib.request
def get(u):
    try:
        with urllib.request.urlopen(u, timeout=60) as r: return r.read()
    except Exception as e: print("ERR",u,e); return b""
R="b5daee790bf7f94da74232259b4d8388dd2b80a7"
req=urllib.request.Request(f"https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo/resolve/{R}/gguf/vieneu-v3-turbo-q8_0.gguf",headers={"Range":"bytes=0-131071"})
raw=urllib.request.urlopen(req,timeout=60).read()
i=raw.find(b"audiocpp.embedded_files.data")+28+4+4+8
emb=raw[i:i+41582]; o=(0,2152,3260,10645,32965,41582)
print("CFG",emb[:2152].decode()); print("CODEC",emb[3260:10645].decode())
T=json.loads(get("https://huggingface.co/api/models/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano/tree/main") or b"[]")
for t in T:
    print("MOSS",t["path"],t.get("size"))
    if t["path"].endswith(".py"):
        s=get("https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano/resolve/main/"+t["path"]).decode()
        for n,l in enumerate(s.split("\n")):
            if re.search(r"gelu|LayerNorm\(|max_period|def apply_rope|rms",l,re.I): print("PY",t["path"],n+1,l)
