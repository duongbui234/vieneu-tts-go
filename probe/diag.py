import re,sys,json,numpy as np
from huggingface_hub import HfApi,snapshot_download,hf_hub_download
rev="b5daee790bf7f94da74232259b4d8388dd2b80a7"; R="pnnbao-ump/VieNeu-TTS-v3-Turbo"
t=[(f.path,f.size) for f in HfApi().list_repo_tree(R,revision=rev,recursive=True) if hasattr(f,"size") and "voices/" not in f.path]; print("REF files",t)
for p,_ in t:
    if p.endswith("acoustic_cached.onnx"):
        b=open(hf_hub_download(R,p,revision=rev),"rb").read(); import collections
        ops=collections.Counter(re.findall(rb"DynamicQuantizeLinear|MatMulInteger|DynamicQuantizeMatMul|MatMulNBits|DequantizeLinear|RMSNorm|LayerNorm|Attention|Softmax",b)); print("REF ops",p,len(b),dict(ops)); 
        names=re.findall(rb"[A-Za-z0-9_./]*(?:qkv|o_proj|ff_up)[A-Za-z0-9_./]*",b); print("REF names",p,sorted(set(names))[:20])
