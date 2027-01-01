import sys,json,numpy as np
src=open("probe/v3ref.py").read().split("def dump(")[0]; exec(src)
from huggingface_hub import snapshot_download
d=snapshot_download("pnnbao-ump/VieNeu-TTS-v3-Turbo",revision="b5daee790bf7f94da74232259b4d8388dd2b80a7",allow_patterns=["onnx_update/*"])
def fields(b):
    p=0
    def vi():
        nonlocal p; r=s=0
        while True:
            x=b[p]; p+=1; r|=(x&127)<<s; s+=7
            if x<128: return r
    while p<len(b):
        k=vi(); f,w=k>>3,k&7
        if w==0: v=vi()
        elif w==1: v=b[p:p+8]; p+=8
        elif w==5: v=b[p:p+4]; p+=4
        else: n=vi(); v=b[p:p+n]; p+=n
        yield f,v
gr=dict(fields(open(d+"/onnx_update/vieneu_acoustic_cached.onnx","rb").read()))[7]; init={}; nodes=[]
for f,v in fields(gr):
    if f==5:
        dims=[];raw=None;ty=0;nm="";i32=[]
        for a,x in fields(v):
            if a==1: dims+=[x] if isinstance(x,int) else list(x)
            elif a==2: ty=x
            elif a==8: nm=x.decode()
            elif a==9: raw=x
            elif a==5: i32.append(x)
            elif a==4: raw=x
        T={1:"<f4",2:"u1",3:"i1",7:"<i8",6:"<i4"}.get(ty)
        if T and raw is not None: init[nm]=np.frombuffer(raw,T)
        elif i32: init[nm]=np.frombuffer(bytes(i32[0]),np.uint8).astype("i8") if not isinstance(i32[0],int) else np.array(i32)
        if nm in init and dims and np.prod(dims)==init[nm].size: init[nm]=init[nm].reshape(dims)
    elif f==1:
        n=dict(i=[],o=[],op="")
        for a,x in fields(v):
            if a==1:n["i"].append(x.decode())
            elif a==2:n["o"].append(x.decode())
            elif a==4:n["op"]=x.decode()
        nodes.append(n)
mm=[n for n in nodes if n["op"]=="MatMulInteger"]; W=[]
for n in mm:
    base=n["i"][1]; sc=[k for k in init if k.startswith(base.replace("_quantized","")) and "scale" in k]; zp=init.get(n["i"][3]) if len(n["i"])>3 else 0
    w=init[base].astype("f8")-np.asarray(zp,"f8"); W.append(w*np.asarray(init[sc[0]],"f8")); print("REF int8",base,init[base].shape,init[base].dtype,"scale",np.shape(init[sc[0]]),"zp",np.ravel(zp)[:1],n["o"])
def dq(x):
    x=np.asarray(x,"f4"); lo,hi=min(0,x.min()),max(0,x.max()); s=(hi-lo)/255; z=np.clip(np.round(-lo/s),0,255); return (np.clip(np.round(x/s)+z,0,255)-z)*s
m=M(G(md+"/bf16.gguf")); n1,q3,qn,kn,o,n2,g,u,dn=m.A[0]
rel=lambda a,b: float(np.linalg.norm(a-b)/np.linalg.norm(b))
by={t.T.shape+(i,):t.T for i,t in enumerate(W)}
def near(w): return min(W,key=lambda t: rel(t.T,w) if t.T.shape==w.shape else 9)
ww={k:near(w) for k,w in dict(q3=q3,o=o,g=g,u=u,d=dn).items()}; print("REF int8 weights against bf16",{k:rel(ww[k].T,w) for k,w in dict(q3=q3,o=o,g=g,u=u,d=dn).items()})
def sim(x,pos):
    S=len(x); x=x+m.slot[pos]; Q,K,V=(dq(rms(x,n1,m.eps))@ww["q3"]).reshape(S,3,8,96).transpose(1,2,0,3); a=attn(rms(Q,qn,m.eps),rms(K,kn,m.eps),V,0).transpose(1,0,2).reshape(S,-1)
    x=x+dq(a)@ww["o"]; z=dq(rms(x,n2,m.eps)); x=x+dq(silu(z@ww["g"])*(z@ww["u"]))@ww["d"]; return rms(x,m.an,m.eps)
import onnxruntime as ort; s=ort.InferenceSession(d+"/onnx_update/vieneu_acoustic_cached.onnx"); rng=np.random.default_rng(0); e=np.zeros((1,8,0,96),"f4")
for t in range(3):
    x=np.stack([m.te[rng.integers(419)]+m.ae[3][rng.integers(1024)],m.te[5]]); r=s.run(None,{"token_emb":x[None].astype("f4"),"position_ids":np.array([[0,1]],np.int64),"past_k_0":e,"past_v_0":e})[0][0]
    f=m.ac(x,[0,1],[None]); q=sim(x,[0,1]); print("REF acoustic: full precision vs official int8",rel(f[0],r[0]),rel(f[1],r[1]),"| same int8 steps simulated",rel(q[0],r[0]),rel(q[1],r[1]))
