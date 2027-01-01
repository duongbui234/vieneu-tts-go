"""Reference values for internal/v3turbo. usage: v3ref.py OUTDIR MODELDIR
numpy float64 model on the GGUF weights (q8, bf16). Checked against the official export onnx_update/ of the same
checkpoint: backbone equal to 7e-7, acoustic decoder to 1e-7 when its INT8 steps are simulated."""
import sys,struct,json,time,os,numpy as np
out,md=sys.argv[1:3]; os.makedirs(out,exist_ok=True)
S1="sˈin tʃˈaː2w, ɗˈəɪ lˌaː2 kˈə1w nˈɔɜj ɗˈə2w t̪ˈiɛn kˌuə4 vˈaɪ nˈuː tʃˈa6j hwˈaː2n t̪wˈaː2n bˈa2ŋ ɣˈɔ."
S2="sˈaːɜŋ nˈaj tʃˈəː2j sˈɛ lˈe-6ɲ, mˈɛ6 fˈaː mˈo6t̪ ˈəɜm tʃˈaː2 nˈɔɜŋ ɹˈo2j ŋˈo2j bˈen kˈyə4 sˈo4, kˈe4 tʃˌɔ tʃˈuɜŋ t̪ˈoj ŋˈɛ kˈə1w tʃwˈiɛ6n vˈe2 kˌɔn ɗˈyə2ŋ lˈaː2ŋ ŋˈa2j sˈyə."
CASES=[("short",S1,"xuan_vinh",45),("long",S2,"doan_trang",45)]
def voice(v):
    c=np.array([[int(x) for x in l.split()] for l in open(f"{md}/voices/{v}/ref_codes.txt") if l.strip()],np.int64)
    e=np.array(open(f"{md}/voices/{v}/speaker.emb.txt").read().replace(","," ").split(),np.float32)
    return c,e
class G:
    def __init__(s,path):
        s.r=open(path,"rb").read(); s.p=4
        N={0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
        def rd(f):
            v=struct.unpack_from("<"+f,s.r,s.p)[0]; s.p+=struct.calcsize("<"+f); return v
        def st():
            n=rd("Q"); v=s.r[s.p:s.p+n]; s.p+=n; return v.decode()
        def val(t):
            if t==8: return st()
            if t==9:
                et=rd("I"); n=rd("Q")
                if et==8: return [st() for _ in range(n)]
                z=struct.calcsize(N[et]); v=s.r[s.p:s.p+n] if et==0 else struct.unpack_from(f"<{n}{N[et]}",s.r,s.p); s.p+=z*n; return v
            return rd(N[t])
        rd("I"); nt=rd("Q"); nk=rd("Q"); kv={}
        for _ in range(nk): k=st(); kv[k]=val(rd("I"))
        inf=[]
        for _ in range(nt): st(); nd=rd("I"); d=[rd("Q") for _ in range(nd)]; inf.append((rd("I"),rd("Q")))
        ds=(s.p+31)//32*32; k=0; s.t={}
        for name,rk,(ty,off) in zip(kv["audiocpp.tensor_names"],kv["audiocpp.tensor_ranks"],inf):
            s.t[name]=(list(kv["audiocpp.tensor_shapes"][k:k+rk]),ty,ds+off); k+=rk
        e=kv["audiocpp.embedded_files.data"]; o=kv["audiocpp.embedded_files.offsets"]
        s.files={n:e[o[i]:o[i+1]].decode() for i,n in enumerate(kv["audiocpp.embedded_files.names"]) if n.endswith(".json")}
    def w(s,name):
        sh,ty,o=s.t["model_weights/"+name]; n=int(np.prod(sh))
        if ty==0: a=np.frombuffer(s.r,"<f4",n,o)
        elif ty==1: a=np.frombuffer(s.r,"<f2",n,o)
        elif ty==30: a=(np.frombuffer(s.r,"<u2",n,o).astype("<u4")<<16).view("<f4")
        else:
            b=np.frombuffer(s.r,np.dtype([("s","<f2"),("q","i1",32)]),n//32,o); a=(b["s"].astype("f8")[:,None]*b["q"]).reshape(-1)
        return a.reshape(sh).astype("f8")
def rms(x,w,eps): return x/np.sqrt((x*x).mean(-1,keepdims=True)+eps)*w
def silu(x): return x/(1+np.exp(-x))
def attn(q,k,v,past):          # q [H,S,d], k,v [H,past+S,d], causal
    s=q@k.transpose(0,2,1)/np.sqrt(q.shape[-1]); S,T=s.shape[1:]
    s=np.where(np.arange(T)[None]<=np.arange(S)[:,None]+past,s,-np.inf); s=np.exp(s-s.max(-1,keepdims=True)); return s/s.sum(-1,keepdims=True)@v
class M:
    def __init__(s,g):
        c=s.c=json.loads(g.files["config.json"]); w=g.w; s.eps=c.get("rms_norm_eps",1e-6)
        s.H,s.K,s.d=c["num_attention_heads"],c["num_key_value_heads"],c["head_dim"]; s.h=c["local_num_attention_heads"]
        s.te=w("text_embeddings.weight"); s.ae=[w(f"audio_embeddings.{i}.weight") for i in range(c["n_vq"])]
        s.x=[w(f"xvec_proj.{n}") for n in ("0.weight","0.bias","1.weight","1.bias")]
        names=["input_layernorm","self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj","self_attn.q_norm","self_attn.k_norm","post_attention_layernorm","mlp.gate_proj","mlp.up_proj","mlp.down_proj"]
        s.L=[[w(f"semantic_backbone.layers.{i}.{n}.weight") for n in names] for i in range(c["num_hidden_layers"])]; s.n=w("semantic_backbone.norm.weight")
        ln=["norm1","attn.qkv","attn.q_norm","attn.k_norm","attn.o_proj","norm2","ff_gate","ff_up","ff_down"]
        s.A=[[w(f"acoustic_decoder.layers.{i}.{n}.weight") for n in ln] for i in range(c["local_num_hidden_layers"])]; s.an=w("acoustic_decoder.norm.weight"); s.slot=w("acoustic_decoder.slot_pos_emb.weight")
    def anchor(s,e):
        v=s.x[0]@e.astype("f8")+s.x[1]; v=(v-v.mean())/np.sqrt(v.var()+1e-5); return v*s.x[2]+s.x[3]
    def rope(s,x,pos):
        a=pos[:,None]/s.c["rope_theta"]**(np.arange(0,s.d,2)/s.d); x1,x2=np.split(x,2,-1); co,si=np.cos(a),np.sin(a); return np.concatenate([x1*co-x2*si,x2*co+x1*si],-1)
    def back(s,x,kv):
        S=len(x); past=kv[0][0].shape[1] if kv[0] else 0; pos=np.arange(S)+past; sp=lambda y,n: y.reshape(S,n,s.d).transpose(1,0,2)
        for i,(n1,q,k,v,o,qn,kn,n2,g,u,d) in enumerate(s.L):
            z=rms(x,n1,s.eps); Q=s.rope(rms(sp(z@q.T,s.H),qn,s.eps),pos); Kk=s.rope(rms(sp(z@k.T,s.K),kn,s.eps),pos); V=sp(z@v.T,s.K)
            if kv[i]: Kk=np.concatenate([kv[i][0],Kk],1); V=np.concatenate([kv[i][1],V],1)
            kv[i]=(Kk,V); r=s.H//s.K; a=attn(Q,Kk.repeat(r,0),V.repeat(r,0),past); x=x+a.transpose(1,0,2).reshape(S,-1)@o.T
            z=rms(x,n2,s.eps); x=x+(silu(z@g.T)*(z@u.T))@d.T
        return rms(x,s.n,s.eps)
    def ac(s,x,pos,kv):
        S=len(x); past=kv[0][0].shape[1] if kv[0] else 0; x=x+s.slot[pos]; D=x.shape[1]//s.h
        for i,(n1,q3,qn,kn,o,n2,g,u,d) in enumerate(s.A):
            Q,K,V=(rms(x,n1,s.eps)@q3.T).reshape(S,3,s.h,D).transpose(1,2,0,3); Q=rms(Q,qn,s.eps); K=rms(K,kn,s.eps)
            if kv[i]: K=np.concatenate([kv[i][0],K],1); V=np.concatenate([kv[i][1],V],1)
            kv[i]=(K,V); x=x+attn(Q,K,V,past).transpose(1,0,2).reshape(S,-1)@o.T; z=rms(x,n2,s.eps); x=x+(silu(z@g.T)*(z@u.T))@d.T
        return rms(x,s.an,s.eps)
    def run(s,ids,ref,emb,n,pen):
        c=s.c; an=s.anchor(emb); rows=[s.te[t] for t in [c["default_style_token_id"],c["text_prompt_start_token_id"],*ids,c["text_prompt_end_token_id"]]]
        rows+=[s.te[c["audio_ref_slot_token_id"]]+sum(s.ae[j][f[j]] for j in range(16)) for f in ref]
        kv=[None]*len(s.L); h=s.back(np.array(rows)+an,kv)[-1]; sgs=s.te[c["speech_generation_start_token_id"]]; fr=[]; hist=[[] for _ in range(16)]; first=None; gap=9
        for t in range(n):
            ak=[None]*len(s.A); o=s.ac(np.array([h,sgs]),[0,1],ak); txt=s.te@o[0]; l=s.ae[0]@o[1]
            if first is None: first=(txt,l)
            f=[]
            for j in range(16):
                if j: l=s.ae[j]@s.ac(s.ae[j-1][f[-1]][None],[j+1],ak)[0]
                l=l.copy()
                if pen!=1:
                    for q in set(hist[j][-64:]): l[q]=l[q]*pen if l[q]<0 else l[q]/pen
                top=np.partition(l,-2)[-2:]; gap=min(gap,top[1]-top[0]); f.append(int(l.argmax())); hist[j].append(f[-1])
            fr.append(f)
            if txt.argmax()==c["speech_generation_end_token_id"]: break
            h=s.back((sgs+sum(s.ae[j][f[j]] for j in range(16))+an)[None],kv)[0]
        return first,fr,gap
def dump(name,cs): json.dump(cs,open(f"{out}/{name}.json","w"),ensure_ascii=False); print("REF wrote",name,len(cs))
def case(n,ph,v,ids,first,fr,frp): return dict(name=n,phonemes=ph,voice=v,tokens=ids,semantic=[float(x) for x in first[0]],slot0=[float(x) for x in first[1]],frames=fr,penalized=frp)
from tokenizers import Tokenizer
res={}
for kind in ("q8","bf16"):
    g=G(f"{md}/{kind}.gguf"); tk=Tokenizer.from_str(g.files["tokenizer.json"]); m=M(g)
    if kind=="q8":
        import base64; print("REF tokjson",base64.b64encode(g.files["tokenizer.json"].encode()).decode()); print("REF cfgjson",base64.b64encode(g.files["config.json"].encode()).decode())
        T=[S1,S2,""," ","  ","a","<|emotion_1|>","<|emotion_0|> sˈin tʃˈaː2w!","sˈin<|emotion_3|>tʃˈaː2w","tʃˈaː2w  ,  ɗˈəɪ \n\n lˌaː2\t.","<en>hello</en> wɜːld","123 4.5%","Xin chào Việt Nam","Xin chào Việt Nam","😀 你好 !?…","it's we'RE don't","<|emotion_9|> <|bos|><|unk|>","ˈ ˌ ː t̪ d̪","a\r\n b\r\n","  a   b  ","—“x”—","\u00a0a\u3000b","\x00\x7f","ſ 's 'S K"]
        dump("tokenizer",[dict(text=t,ids=tk.encode(t,add_special_tokens=False).ids) for t in T]); print("REF tokcases",base64.b64encode(open(f"{out}/tokenizer.json","rb").read()).decode())
    cs=[]
    for n,ph,v,k in CASES:
        ids=tk.encode(ph,add_special_tokens=False).ids; ref,emb=voice(v); t=time.time(); first,fr,gp=m.run(ids,ref,emb,k,1.0); _,frp,gp2=m.run(ids,ref,emb,k,1.2)
        print("REF",kind,n,"prompt",len(ids)+3+len(ref),"frames",len(fr),len(frp),"smallest top-2 gap %.2g %.2g"%(gp,gp2),"%.1fs"%(time.time()-t)); cs.append(case(n,ph,v,ids,first,fr,frp))
    dump(kind,cs); res[kind]=cs; del m,g
    if kind=="q8":
        import gzip
        r=lambda v:[float("%.6g"%x) for x in v]
        c=dict(cs[0]); c["semantic"]=r(c["semantic"]); c["slot0"]=r(c["slot0"]); b=base64.b64encode(gzip.compress(json.dumps(c,ensure_ascii=False).encode(),9)).decode()
        for i in range(0,len(b),4000): print("REFSHORT",i,b[i:i+4000])
