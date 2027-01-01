import re,sys,unicodedata,collections,gzip,base64,os,bz2,urllib.request,sqlite3,glob
ON=["ngh","ch","gh","gi","kh","ng","nh","ph","qu","th","tr","b","c","d","g","h","k","l","m","n","p","r","s","t","v","x",""]
RH=set("a ac ach ai am an ang anh ao ap at au ay e ec ech em en eng enh eo ep et eu i ia ich iec iem ien ieng iep iet ieu im in inh ip it iu o oa oac oach oai oan oang oanh oap oat oay oc oe oen oeo oi om on ong ooc oong op ot u ua uan uat uay uc ue uech uenh ui um un ung uo uoc uoi uom uon uong uot uou up ut uu uy uya uych uyen uyet uynh uyt uyu y yem yen yet yeu".split())
def ok(s): return any(s.startswith(o) and s[len(o):] in RH for o in ON)
def sk(w): return ''.join('d' if c=='đ' else c for c in unicodedata.normalize('NFD',w) if not unicodedata.combining(c))
def count(name,texts):
    u=collections.Counter(); b=collections.Counter(); memo={}; seen=set()
    def s(w):
        if w not in memo:
            k=sk(w); memo[w]=k if w.isalpha() and k.isascii() and ok(k) else ''
        return memo[w]
    for t in texts:
        for line in unicodedata.normalize('NFC',t).lower().split('\n'):
            line=line.strip()
            if not line or line in seen: continue
            seen.add(line)
            for part in re.split(r'[^\w\s-]|[\d_]',line):
                prev=''
                for w in re.split(r'[\s-]+',part):
                    k=s(w) if w else ''
                    if k:
                        u[k]+=1
                        if prev: b[prev+' '+k]+=1
                    prev=k
    print('OUT',name,'tokens',sum(u.values()),'types',len(u),'pairs',len(b),flush=True)
    d='\n'.join(f'{k} {v}' for k,v in u.most_common())+'\n\n'+'\n'.join(f'{k} {v}' for k,v in b.most_common() if v>=3)
    e=base64.b64encode(gzip.compress(d.encode(),9)).decode()
    for i in range(0,len(e),4000): print(f'DATA {name}',e[i:i+4000])
from huggingface_hub import HfApi,hf_hub_download
R='undertheseanlp/UTS_VLC'; a=HfApi(); i=a.dataset_info(R,files_metadata=True)
print('OUT licence',i.card_data.get('license') if i.card_data else None,i.sha)
fs=[(f.rfilename,f.size) for f in i.siblings]
by=collections.Counter(); n=collections.Counter()
for f,z in fs: k='/'.join(f.split('/')[:2])+' '+f.rsplit('.',1)[-1]; by[k]+=z or 0; n[k]+=1
for k,v in by.most_common(25): print('OUT file',k,n[k],v)
def laws():
    for f,z in fs:
        if f.endswith('.md') and f.startswith('data/'):
            t=open(hf_hub_download(R,f,repo_type='dataset'),encoding='utf-8',errors='ignore').read()
            yield re.sub(r'^---\n.*?\n---\n','',t,flags=re.S)
    for f,z in fs:
        if f.endswith('.sqlite'):
            c=sqlite3.connect(hf_hub_download(R,f,repo_type='dataset'))
            for (t,) in c.execute("select name from sqlite_master where type='table'").fetchall():
                cols=[r[1] for r in c.execute(f'pragma table_info("{t}")')]; print('OUT table',f,t,cols[:20])
                for col in cols:
                    if col.lower() in('content','text','body','markdown','full_text'):
                        for (x,) in c.execute(f'select "{col}" from "{t}"'):
                            if isinstance(x,str): yield x
try: count('law',laws())
except Exception as e: print('OUT law failed',repr(e)[:300])
try:
    r=urllib.request.urlopen('https://downloads.tatoeba.org/exports/per_language/vie/vie_sentences.tsv.bz2',timeout=120).read()
    count('tatoeba',(l.split('\t')[-1] for l in bz2.decompress(r).decode().split('\n')))
except Exception as e: print('OUT tatoeba failed',repr(e)[:300])
