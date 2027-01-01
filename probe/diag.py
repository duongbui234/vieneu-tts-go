import sys,re,json,numpy as np
src=open("probe/v3ref.py").read().split("def dump(")[0]; sys.argv=["x",sys.argv[1],sys.argv[2]]; exec(src)
from huggingface_hub import snapshot_download
rev="b5daee790bf7f94da74232259b4d8388dd2b80a7"
d=snapshot_download("pnnbao-ump/VieNeu-TTS-v3-Turbo",revision=rev,allow_patterns=["onnx_update/*","update/*"])
import glob,os; print("REF files",[(f[len(d):],os.path.getsize(f)) for f in glob.glob(d+"/*/*")])
g=G(md+"/bf16.gguf"); cg=json.loads(g.files["config.json"])
for p in ("onnx_update","update"):
    c=json.load(open(f"{d}/{p}/config.json")); print("REF config diff",p,{k:(cg.get(k),c.get(k)) for k in set(cg)|set(c) if cg.get(k)!=c.get(k)})
print("REF tok same",[g.files["tokenizer.json"]==open(f"{d}/{p}/tokenizer.json").read() for p in ("onnx_update","update")])
rel=lambda a,b: float(np.linalg.norm(a-b)/np.linalg.norm(b))
raw=open(d+"/update/model.safetensors","rb").read(); n=int.from_bytes(raw[:8],"little"); H=json.loads(raw[8:8+n])
def sw(name):
    h=H[name]; a,b=h["data_offsets"]; t={"F32":"<f4","F16":"<f2"}.get(h["dtype"]); x=raw[8+n+a:8+n+b]
    return (np.frombuffer(x,t) if t else (np.frombuffer(x,"<u2").astype("<u4")<<16).view("<f4")).reshape(h["shape"]).astype("f8")
print("REF st dtypes",{v["dtype"] for k,v in H.items() if k!="__metadata__"})
bad=[(k,rel(g.w(k),sw(k))) for k in (x[len("model_weights/"):] for x in g.t if x.startswith("model_weights/")) if k in H]
bad.sort(key=lambda t:-t[1]); print("REF gguf bf16 vs safetensors, worst",bad[:6],"n",len(bad))
z=np.load(d+"/onnx_update/vieneu_v3_heads.npz"); print("REF heads",{k:(z[k].shape,str(z[k].dtype)) for k in z.files})
print("REF heads vs gguf text",rel(g.w("text_embeddings.weight"),z["text_emb"]),"audio",[round(rel(g.w(f"audio_embeddings.{i}.weight"),z["audio_emb"][i]),5) for i in range(16)],"xvec",rel(g.w("xvec_proj.0.weight"),z["xvec_w"]),rel(g.w("xvec_proj.0.bias"),z["xvec_b"]),rel(g.w("xvec_proj.1.weight"),z["xvec_ln_w"]),"eps",z["xvec_ln_eps"])
from tokenizers import Tokenizer
from vieneu._v3_turbo_engine.onnx_runtime_lite import OnnxV3LiteEngine as E
e=E(onnx_dir=d+"/onnx_update"); tk=Tokenizer.from_str(g.files["tokenizer.json"])
cos=lambda a,b: float(np.dot(a,b)/np.linalg.norm(a)/np.linalg.norm(b))
class S:  # safetensors as a G
    files=g.files
    def w(s,k): return sw(k)
ref,emb=voice("xuan_vinh"); an=e._speaker_anchor(emb); rows=e._build_rows(S1,ref,16); p=e._embed_rows(rows,an); hid=e.sess_pre.run(None,{"inputs_embeds":p})[0][0]
for name,gg in (("bf16",g),("f32",S())):
    m=M(gg); print("REF",name,"anchor",rel(m.anchor(emb),an))
    for th in (None,1e4,1e6):
        if th: m.c["rope_theta"]=th
        h=m.back(p[0].astype("f8"),[None]*len(m.L)); print("REF",name,"theta",m.c["rope_theta"],"prefill hidden from same embeds: rel err last",rel(h[-1],hid[-1]),"first",rel(h[0],hid[0]),"all",rel(h,hid),"cos",cos(h[-1],hid[-1]))
    o=e.sess_ac.run(None,{"token_emb":np.stack([hid[-1],e.text_emb[e.sgs]])[None].astype("f4"),"position_ids":np.array([[0,1]],np.int64),**e._empty_past()})[0][0]
    a=m.ac(np.stack([hid[-1],e.text_emb[e.sgs]]).astype("f8"),[0,1],[None]*len(m.A)); print("REF",name,"acoustic from same input rel err",rel(a[0],o[0]),rel(a[1],o[1]))
