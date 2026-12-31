import sys,struct,hashlib,json,numpy as np
raw=open(sys.argv[1],"rb").read(); p=4
N={0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
def rd(f):
    global p
    v=struct.unpack_from("<"+f,raw,p)[0]; p+=struct.calcsize("<"+f); return v
def s():
    global p
    n=rd("Q"); v=raw[p:p+n]; p+=n; return v.decode()
def val(t):
    global p
    if t==8: return s()
    if t==9:
        et=rd("I"); n=rd("Q")
        if et==8: return [s() for _ in range(n)]
        z=struct.calcsize(N[et]); v=raw[p:p+n] if et==0 else struct.unpack_from(f"<{n}{N[et]}",raw,p); p+=z*n; return v
    return rd(N[t])
rd("I"); nt=rd("Q"); nk=rd("Q"); kv={}
for _ in range(nk):
    k=s(); kv[k]=val(rd("I"))
inf=[]
for _ in range(nt):
    s(); nd=rd("I"); d=[rd("Q") for _ in range(nd)]; inf.append((d,rd("I"),rd("Q")))
ds=(p+31)//32*32; k=0
for name,rk,(d,ty,off) in zip(kv["audiocpp.tensor_names"],kv["audiocpp.tensor_ranks"],inf):
    sh=kv["audiocpp.tensor_shapes"][k:k+rk]; k+=rk; n=int(np.prod(sh)); o=ds+off
    if ty==0: a=np.frombuffer(raw,"<f4",n,o)
    elif ty==1: a=np.frombuffer(raw,"<f2",n,o).astype("<f4")
    elif ty==30: a=(np.frombuffer(raw,"<u2",n,o).astype("<u4")<<16).view("<f4")
    else:
        b=np.frombuffer(raw,np.dtype([("s","<f2"),("q","i1",32)]),n//32,o); a=(b["s"].astype("<f4")[:,None]*b["q"].astype("<f4")).reshape(-1)
    print(name,"["+" ".join(map(str,sh))+"]",hashlib.sha256(a.astype("<f4").tobytes()).hexdigest())
e=kv["audiocpp.embedded_files.data"]; o=kv["audiocpp.embedded_files.offsets"]
for i,n in enumerate(kv["audiocpp.embedded_files.names"]): print("EMB",n,hashlib.sha256(e[o[i]:o[i+1]]).hexdigest())
