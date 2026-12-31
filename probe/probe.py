import hashlib, json, struct, urllib.request
R="b5daee790bf7f94da74232259b4d8388dd2b80a7"; B="https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo"
def get(u):
    with urllib.request.urlopen(u, timeout=300) as r: return r.read()
def tree(p):
    u=f"https://huggingface.co/api/models/pnnbao-ump/VieNeu-TTS-v3-Turbo/tree/{R}{p}?recursive=true&limit=1000"
    return json.loads(get(u))
T=tree("")
print("NFILES",len(T))
for t in T:
    if t["type"]=="file" and (t["path"].startswith("gguf/") or t["path"]=="speaker_encoder.onnx"):
        d=get(f"{B}/resolve/{R}/{t['path']}")
        h=hashlib.sha256(d).hexdigest()
        g=hashlib.sha1(b"blob %d\0"%len(d)+d).hexdigest()
        l=t.get("lfs",{}).get("oid") if t.get("lfs") else None
        ok = (l==h) if l else (g==t["oid"])
        print("FILE",t["path"],t["size"],len(d),h,"lfs" if l else "git","OK" if ok and t["size"]==len(d) else "BAD")
        if t["path"].endswith(".gguf"):
            open(t["path"].split("/")[-1],"wb").write(d)
d=get("https://github.com/pnnbao97/sea-g2p/releases/download/v0.13.1/sea_g2p.bin")
print("FILE sea_g2p.bin",len(d),hashlib.sha256(d).hexdigest())
N={0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
def dump(fn):
    raw=open(fn,"rb").read(); p=0
    def rd(f):
        nonlocal p
        v=struct.unpack_from("<"+f,raw,p)[0]; p+=struct.calcsize("<"+f); return v
    def s():
        nonlocal p
        n=rd("Q"); v=raw[p:p+n]; p+=n; return v.decode("utf8","replace")
    def val(t):
        nonlocal p
        if t==8: return s()
        if t==9:
            et=rd("I"); n=rd("Q")
            if et in (8,9): return ("arr",et,n,[val(et) for _ in range(n)][:4])
            sz=struct.calcsize(N[et]); v=struct.unpack_from(f"<{min(n,12)}{N[et]}",raw,p); p+=sz*n; return ("arr",et,n,v)
        return rd(N[t])
    print("GGUF",fn,len(raw),raw[:4]); p=4; print("ver",rd("I")); nt=rd("Q"); nk=rd("Q"); print("nt",nt,"nk",nk)
    al=32
    for _ in range(nk):
        k=s(); t=rd("I"); v=val(t); print("KV",k,t,str(v)[:300])
        if k=="general.alignment": al=v
    inf=[]
    for _ in range(nt):
        n=s(); nd=rd("I"); dims=[rd("Q") for _ in range(nd)]; ty=rd("I"); off=rd("Q"); inf.append((n,dims,ty,off))
    ds=(p+al-1)//al*al; print("info_end",p,"data_start",ds,"align",al)
    for i in inf[:12]+inf[-4:]: print("T",i)
    import collections; print("types",collections.Counter(i[2] for i in inf),"ranks",collections.Counter(len(i[1]) for i in inf))
import glob
for f in sorted(glob.glob("*.gguf")): dump(f)
