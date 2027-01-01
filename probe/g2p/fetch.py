"""Takes random rows of public text sets on Hugging Face, for counting and measuring.

Only the standard library. The text goes to the log encrypted (see the workflow), as it is
other people's and has no place in a public log.
"""
import json, random, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor

API = "https://datasets-server.huggingface.co/"
SETS = [
    # name, dataset, config, split, rows to take, column, longest text kept of a row
    ("web", "HuggingFaceFW/fineweb-2", "vie_Latn", "train", 3200, "text", 6000),
    ("wiki", "wikimedia/wikipedia", "20231101.vi", "train", 2400, "text", 4000),
    ("law", "undertheseanlp/UTS_VLC", "2026", None, 60, "content", 20000),
]
random.seed(20270102)
END = 0  # when to stop asking


def get(path, **args):
    err = "no time left"
    url = API + path + "?" + urllib.parse.urlencode(args)
    for attempt in range(3):
        if time.time() > END:
            break
        try:
            with urllib.request.urlopen(url, timeout=25) as r:
                return json.load(r)
        except Exception as e:
            err = e
            time.sleep(3 + random.random() * 4)
    print("lost", url, err, file=sys.stderr)
    return None


def main(out):
    with open(out, "w", encoding="utf-8") as f:
        for name, dataset, config, split, want, column, longest in SETS:
            global END
            END = time.time() + 200
            began = time.time()
            splits = get("splits", dataset=dataset)
            mine = [s for s in splits["splits"] if s["config"] == config] if splits else []
            if split is None and mine:
                split = mine[0]["split"]
            first = get("rows", dataset=dataset, config=config, split=split, offset=0, length=1)
            if not first:
                print(name, "not served", [s["split"] for s in mine], file=sys.stderr)
                continue
            total = first["num_rows_total"]
            columns = [c["name"] for c in first["features"]]
            if column not in columns:
                column = next(c for c in columns if c in ("text", "content", "markdown"))
            size = 50
            starts = [random.randrange(0, max(1, total - size)) for _ in range(want // size)]
            with ThreadPoolExecutor(4) as pool:
                pages = list(pool.map(lambda o: get("rows", dataset=dataset, config=config, split=split, offset=o, length=size), starts))
            n = chars = 0
            for page in pages:
                for row in (page or {}).get("rows", []):
                    text = (row["row"].get(column) or "")[:longest]
                    if text:
                        f.write(json.dumps({"s": name, "t": text}, ensure_ascii=False) + "\n")
                        n += 1
                        chars += len(text)
            print(name, "rows", n, "of", total, "characters", chars, "columns", columns, "pages", sum(1 for p in pages if p), "of", len(pages), "seconds", round(time.time() - began), file=sys.stderr)


main(sys.argv[1])
