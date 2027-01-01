import base64, http.client, json, os, signal, socket, subprocess, sys, threading, time
A = "127.0.0.1", 8080
T = "Xin chào các bạn, đây là giọng đọc tiếng Việt viết bằng Go."
LONG = " ".join([T] * 12)
def out(*a): print("OUT", *a, flush=True)
def curl(*a):
    p = subprocess.run(["curl", "-sS", "-m", "120", *a], capture_output=True)
    return p.stdout, p.stderr.decode()
U = "http://127.0.0.1:8080"
log = open("/tmp/serve.log", "w")
t0 = time.time()
srv = subprocess.Popen(["/tmp/vieneu", "serve"], stderr=log, stdout=log)
while True:
    try: socket.create_connection(A, 1).close(); break
    except OSError:
        if srv.poll() is not None: print(open("/tmp/serve.log").read()); sys.exit(1)
        time.sleep(.02)
out(f"server ready after {time.time()-t0:.2f} s")
def rss(): return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(srv.pid)])) // 1024
J = ["-H", "Content-Type: application/json"]
W = "\n%{http_code} %{content_type} ttfb=%{time_starttransfer} total=%{time_total} bytes=%{size_download}"
for path in "/health", "/v1/models", "/v1/voices", "/nope":
    o, e = curl("-w", W, U + path); out(path, o.decode()[:150].replace("\n", " "), "...", o.decode()[-90:].replace("\n", " "), e)
def post(body, *a, file="/tmp/o"):
    o, e = curl("-w", W, "-o", file, *J, "-d", json.dumps(body), *a, U + "/v1/audio/speech"); return o.decode().strip() + e
out("wav", post({"model": "tts-1", "input": T, "voice": "doan_trang", "seed": 7}, file="/tmp/http.wav"))
out("same bytes as the command:", open("/tmp/http.wav", "rb").read() == open("/tmp/a.wav", "rb").read())
out("openai fields", post({"model": "tts-1-hd", "input": T, "voice": "xuan_vinh", "response_format": "wav", "speed": 1.25, "instructions": "vui"}, "-H", "Authorization: Bearer sk-x"))
ref = base64.b64encode(open("/tmp/a.wav", "rb").read()).decode()
open("/tmp/ref.json", "w").write(json.dumps({"input": "Giọng này được nhân bản.", "ref_audio_base64": ref}))
o, e = curl("-w", W, "-o", "/tmp/r.wav", *J, "-d", "@/tmp/ref.json", U + "/v1/audio/speech"); out("ref_audio_base64", o.decode().strip(), e)
o, e = curl("-w", W, "-F", "name=qua-http", "-F", "file=@/tmp/a.wav", U + "/v1/voices/clone"); out("clone", o.decode().replace("\n", " "), e)
out("speech with the clone", post({"input": T, "voice": "qua-http"}))
for b in {"input": T, "voice": "alloy"}, {"input": T, "response_format": "mp3"}, {"input": T, "stream": True}, {"input": "  "}, {"input": "..."}, {"input": T, "speed": 3}, {"input": "a" * 50001}:
    r = post(b); out("error", json.dumps(b, ensure_ascii=False)[:60], "->", r, open("/tmp/o").read().strip())
open("/tmp/big", "wb").write(b"a" * (26 << 20))
o, e = curl("-w", W, *J, "--data-binary", "@/tmp/big", U + "/v1/audio/speech"); out("26 MiB", o.decode().replace("\n", " ")[:250], e)
o, e = curl("-w", W, "-H", "Origin: https://evil.example", "-H", "Sec-Fetch-Site: cross-site", *J, "-d", json.dumps({"input": T}), U + "/v1/audio/speech"); out("other site", o.decode().replace("\n", " ")[:250], e)

def stream(text, rec, take=None, hold=None):
    """rec gets status, first byte, end, seconds of speech; take = hang up after so many bytes; hold = event to wait for before reading on."""
    c = http.client.HTTPConnection(*A, timeout=180); s = time.time()
    c.request("POST", "/v1/audio/speech", json.dumps({"input": text, "response_format": "pcm", "stream": True}).encode(), {"Content-Type": "application/json"})
    r = c.getresponse(); n = len(r.read(1)); rec["status"] = r.status; rec["first"] = time.time() - s
    if hold: hold.wait()
    while d := r.read1(65536):
        n += len(d)
        if take and n >= take: break
    if take: c.sock and c.sock.close(); r.close(); c.close()
    rec["end"] = time.time() - s; rec["audio"] = n / 96000
    return rec
for i in range(3): stream(T, {})
f = sorted(stream(T, {})["first"] for _ in range(10)); out(f"first byte over HTTP, one request at a time, 10 times: median {f[5]*1000:.0f} ms, min {f[0]*1000:.0f}, max {f[-1]*1000:.0f}")
r = stream(LONG, {}); out(f"long stream: {r['audio']:.1f} s of speech, first {r['first']*1000:.0f} ms, end {r['end']:.1f} s, RTF {r['end']/r['audio']:.3f}, RSS {rss()} MB")
def together(n, text):
    rs = [{} for _ in range(n)]; ts = [threading.Thread(target=stream, args=(text, x)) for x in rs]; s = time.time()
    [t.start() for t in ts]; [t.join() for t in ts]; return rs, time.time() - s
rs, d = together(4, T); out("4 at once: first bytes", " ".join(f"{x['first']:.2f}" for x in sorted(rs, key=lambda x: x['first'])), f"s, all done {d:.2f} s")
S = "Xin chào."
rs, d = together(40, S); out("40 at once:", {k: sum(x["status"] == k for x in rs) for k in {x["status"] for x in rs}}, f"all done {d:.1f} s, RSS {rss()} MB")
idle = f[5]
for name, after in ("hang up after the first 0.1 s of a long stream", 9600), :
    v = []
    for _ in range(5):
        stream(LONG, {}, take=after); v.append(stream(T, {})["first"])
    out(f"{name}: next request's first byte {', '.join(f'{x*1000:.0f}' for x in v)} ms (alone {idle*1000:.0f})")
v = []
for _ in range(5):
    s = socket.create_connection(A); b = json.dumps({"input": LONG}).encode()
    s.sendall(b"POST /v1/audio/speech HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(b) + b); time.sleep(1); s.close(); v.append(stream(T, {})["first"])
out(f"hang up in the middle of a long wav: next first byte {', '.join(f'{x*1000:.0f}' for x in v)} ms")
go = threading.Event(); slow = {}; t = threading.Thread(target=stream, args=(LONG, slow), kwargs={"hold": go}); t.start(); time.sleep(.5)
x = stream(T, {}); out(f"a listener that reads nothing: the next request had to wait {x['first']:.1f} s for its first byte"); go.set(); t.join(); out(f"and the slow listener got {slow['audio']:.1f} s of speech")
for n in 1, 2, 3, 4, 6:
    v = sorted(stream(" ".join([T] * n), {})["first"] for _ in range(3)); out(f"first byte for a text of {n} sentences ({len(' '.join([T]*n))} characters): {v[1]*1000:.0f} ms")
def term(text):
    global srv
    res = {}
    def listen():
        c = http.client.HTTPConnection(*A, timeout=180); n = 0
        c.request("POST", "/v1/audio/speech", json.dumps({"input": text, "response_format": "pcm"}).encode(), {"Content-Type": "application/json"}); r = c.getresponse()
        try:
            while d := r.read(4096): n += len(d)
            res["end"] = "complete"
        except (http.client.IncompleteRead, ConnectionError, ValueError) as e: res["end"] = "broken off (" + type(e).__name__ + ")"
        res["audio"] = n / 96000
    t = threading.Thread(target=listen); t.start(); time.sleep(1); s = time.time(); srv.send_signal(signal.SIGTERM); time.sleep(.3)
    try: socket.create_connection(A, 1).close(); new = "accepted"
    except OSError: new = "refused"
    c = srv.wait(); t.join()
    out(f"SIGTERM during a stream: listener got {res['audio']:.1f} s, {res['end']}; new connections {new}; server exit {c} after {time.time()-s:.1f} s")
term(" ".join([T] * 4))
srv = subprocess.Popen(["/tmp/vieneu", "serve"], stderr=log, stdout=log); time.sleep(3)
term(" ".join([T] * 60))
print("\n".join("LOG " + l for l in open("/tmp/serve.log").read().splitlines()[:25])); print("LOG ..."); print("\n".join("LOG " + l for l in open("/tmp/serve.log").read().splitlines()[-8:]))
