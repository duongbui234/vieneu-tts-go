"""Print the graph of an ONNX file with the standard library only."""
import struct, sys
def fields(b):
    i = 0
    def var():
        nonlocal i
        v = s = 0
        while True:
            c = b[i]; i += 1; v |= (c & 127) << s; s += 7
            if c < 128: return v
    while i < len(b):
        k = var(); w = k & 7
        if w == 0: v = var()
        elif w == 1: v = b[i:i+8]; i += 8
        elif w == 2: n = var(); v = b[i:i+n]; i += n
        elif w == 5: v = b[i:i+4]; i += 4
        else: raise ValueError(w)
        yield k >> 3, v
def ints(v): 
    if isinstance(v, int): return [v]
    return [x for _, x in fields(b"".join(b"\x08" + p for p in split(v)))] if v else []
def split(v):
    out, cur = [], b""
    for c in v:
        cur += bytes([c])
        if c < 128: out.append(cur); cur = b""
    return out
s64 = lambda x: x - (1 << 64) if x >> 63 else x
def tensor(b):
    d = dict(dims=[], type=0, name="", raw=b"", nf=0, other=[])
    for f, v in fields(b):
        if f == 1: d["dims"] += ints(v)
        elif f == 2: d["type"] = v
        elif f == 8: d["name"] = v.decode()
        elif f == 9: d["raw"] = v
        elif f == 4: d["nf"] += len(v) // 4
        elif f == 7: d["other"] += [s64(x) for x in ints(v)]
        else: d["other"].append((f, str(v)[:40]))
    return d
def show(t):
    r = t["raw"]; val = ""
    if t["type"] == 7: val = list(struct.unpack(f"<{len(r)//8}q", r)) if r else t["other"]
    elif t["type"] == 1 and len(r) <= 16: val = list(struct.unpack(f"<{len(r)//4}f", r))
    elif t["type"] == 1 and not t["name"]: w = struct.unpack(f"<{len(r)//4}f", r); val = ("min", min(w), "max", max(w))
    return f'{t["name"]} {t["dims"]} type{t["type"]} raw{len(r)} fd{t["nf"]} {val} {t["other"] if t["type"]!=7 else ""}'
def attr(b):
    n, out = "", []
    for f, v in fields(b):
        if f == 1: n = v.decode()
        elif f == 2: out.append(struct.unpack("<f", v)[0])
        elif f == 3: out.append(s64(v))
        elif f == 4: out.append(v.decode("latin1"))
        elif f == 5: out.append(show(tensor(v)))
        elif f == 7: out.append(list(struct.unpack(f"<{len(v)//4}f", v)))
        elif f == 8: out += [s64(x) for x in ints(v)]
        elif f == 6: out.append("GRAPH")
    return f"{n}={out}"
b = open(sys.argv[1], "rb").read()
for f, v in fields(b):
    if f == 7:
        for g, x in fields(v):
            if g == 1:
                i, o, a, op, nm = [], [], [], "", ""
                for h, y in fields(x):
                    if h == 1: i.append(y.decode())
                    elif h == 2: o.append(y.decode())
                    elif h == 3: nm = y.decode()
                    elif h == 4: op = y.decode()
                    elif h == 5: a.append(attr(y))
                print("N", op, "|", ",".join(i), "->", ",".join(o), "|", " ".join(a))
            elif g == 5: print("I", show(tensor(x)))
            elif g in (11, 12): print("IO", g, x[:200])
            else: print("G", g, str(x)[:80])
    else: print("M", f, str(v)[:120])
