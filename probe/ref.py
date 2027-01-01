"""Reference from the official ONNX export. usage: ref.py OUTDIR VOICESDIR"""
import sys,os,time,resource,numpy as np,onnxruntime as ort
from huggingface_hub import snapshot_download
out,voices=sys.argv[1:3]; os.makedirs(out,exist_ok=True)
d=snapshot_download("OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX",revision="ceff0d0749bfb3fa2d61149794ec6feef0d1e1ae",allow_patterns=["*full*","*encode*","*shared*"])
rd=lambda v: np.array([[int(x) for x in l.split()] for l in open(f"{voices}/{v}/ref_codes.txt") if l.strip()],np.int32)
sets={"xuan_vinh":rd("xuan_vinh"),"long":np.concatenate([rd("thien_tam_duc"),rd("adam_bua")]),"doan_trang":rd("doan_trang")}
dec=ort.InferenceSession(d+"/moss_audio_tokenizer_decode_full.onnx",providers=["CPUExecutionProvider"])
enc=ort.InferenceSession(d+"/moss_audio_tokenizer_encode.onnx",providers=["CPUExecutionProvider"])
for n,c in sets.items():
    t=time.time(); a=dec.run(["audio"],{"audio_codes":c[None],"audio_code_lengths":np.array([len(c)],np.int32)})[0]; t=time.time()-t
    m=a[0].mean(0).astype("<f4"); m.tofile(f"{out}/{n}.f32"); np.savetxt(f"{out}/{n}.codes",c,"%d")
    x=m[:min(len(m),384000)]; x.tofile(f"{out}/{n}.in.f32")
    e=enc.run(["audio_codes"],{"waveform":np.stack([x,x])[None],"input_lengths":np.array([len(x)],np.int32)})[0][0]
    np.savetxt(f"{out}/{n}.enc.codes",e,"%d")
    print("REF",n,c.shape,a.shape,m.shape,e.shape,"peak",float(abs(m).max()),"onnx decode RTF %.3f"%(t/(len(m)/48000)))
print("REF maxrss MB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
