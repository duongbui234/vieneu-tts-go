# Writes vi_parity_v0131.json and mini_sea_g2p.bin from what the originals answer, run
# with Python 3 and the package sea-g2p 0.13.1 as
#     python parity.py SEA_G2P VIENEU .
# SEA_G2P is its source at tag v0.13.1, for the strings of its Vietnamese tests, and
# VIENEU the folder with vieneu_utils of the package vieneu 3.9.2. The texts under
# "own" and "raw" are read from the old JSON file, so add a text there, with empty
# strings for the answers, to have it answered.
import ast, glob, hashlib, importlib.metadata, json, os, re, struct, sys

import sea_g2p

SEA_G2P, VIENEU, OUT = sys.argv[1:]
DICTIONARY = os.path.join(os.path.dirname(sea_g2p.__file__), "sea_g2p.bin")
assert importlib.metadata.version("sea-g2p") == "0.13.1"
with open(DICTIONARY, "rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == "4346e690d0711ebc5231e7a42c5c88aaf6e40377e894b4617c018fd81c6f4096"
sys.path.insert(0, VIENEU)
from vieneu_utils import phonemize_text as vieneu


def python_strings(path):
    tree = ast.parse(open(path, encoding="utf-8").read())
    for node in ast.walk(tree):
        # A string that is a statement is a comment.
        for field in ast.iter_child_nodes(node):
            if isinstance(field, ast.Constant) and isinstance(field.value, str) and not isinstance(node, ast.Expr):
                yield field.value


def rust_strings(path):
    source = open(path, encoding="utf-8").read()
    escapes = {"n": "\n", "t": "\t", "r": "\r", "0": "\0"}
    token = r'//[^\n]*|\'(?:[^\'\\]|\\.[^\']*)\'|r(#*)"(.*?)"\1|"((?:[^"\\]|\\.)*)"'
    for m in re.finditer(token, source, re.S):
        if m[2] is not None:
            yield m[2]
        elif m[3] is not None:
            s = re.sub(r"\\\n\s*", "", m[3])
            s = re.sub(r"\\(?:u\{(\w+)\}|x(\w\w))", lambda e: chr(int(e[1] or e[2], 16)), s)
            yield re.sub(r"\\(.)", lambda e: escapes.get(e[1], e[1]), s)


def answer(text):
    normalized = vieneu._normalize_sentence_keep_cues(text, vieneu._get_normalizer())
    return [text, normalized, vieneu.phonemize_text_with_emotions(text)]


def read_dictionary():
    data = open(DICTIONARY, "rb").read()
    counts, starts = struct.unpack_from("<3I", data, 8), struct.unpack_from("<3I", data, 20)
    numbers = lambda start, n: struct.unpack_from(f"<{n}I", data, start)
    offsets = numbers(starts[0], counts[0])
    text = lambda i: data[48 + offsets[i] : data.index(b"\0", 48 + offsets[i])].decode()
    for n, start, size in (counts[1], starts[1], 2), (counts[2], starts[2], 3):
        rows = numbers(start, n * size)
        yield {text(rows[i]): rows[i : i + size] for i in range(0, len(rows), size)}, text


def write_dictionary(path, needed):
    pool, offsets, tables = b"", [], []
    for table, text in read_dictionary():
        tables.append([])
        for word in sorted(needed & table.keys(), key=str.encode):
            for i in table[word]:
                tables[-1].append(len(offsets))
                offsets.append(len(pool))
                pool += text(i).encode() + b"\0"
    pool += b"\0" * (-len(pool) % 4)
    at = 48 + len(pool)
    counts = [len(offsets), len(tables[0]) // 2, len(tables[1]) // 3]
    starts = [at, at + 4 * len(offsets), at + 4 * (len(offsets) + len(tables[0]))]
    rest = offsets + tables[0] + tables[1]
    with open(path, "wb") as f:
        f.write(b"SEAP" + struct.pack("<11I", 2, *counts, *starts, 0, 0, 0, 0) + pool + struct.pack(f"<{len(rest)}I", *rest))


def main():
    json_path = os.path.join(OUT, "vi_parity_v0131.json")
    texts = {}
    for path in sorted(glob.glob(SEA_G2P + "/tests/python/test_*.py")):
        if not path.endswith("test_lang_normalize.py"):  # Thai and Indonesian
            texts |= dict.fromkeys(python_strings(path))
    for path in sorted(glob.glob(SEA_G2P + "/tests/vi_*.rs")) + [SEA_G2P + "/tests/punc.rs"]:
        texts |= dict.fromkeys(rust_strings(path))
    # A word of 4,097 letters is among them, for which G2P there takes minutes, and the
    # address and telephone number of a person, which are not for this repository. Those
    # texts are known by the start of their SHA-256.
    private = "003557e5 021c93fd 321d3165 35e0d25c 6958f133 6bbe9cc5 8904f27b e1999206".split()
    texts = [t for t in texts if len(t) < 1000 and hashlib.sha256(t.encode()).hexdigest()[:8] not in private]
    old = json.load(open(json_path, encoding="utf-8"))
    cases = {
        "upstream": [answer(t) for t in texts],
        "own": [answer(case[0]) for case in old["own"] if case[0] not in texts],
        "raw": [[case[0], "", vieneu._get_g2p().convert(case[0])] for case in old["raw"]],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        section = lambda name: f'"{name}": [\n' + ",\n".join(json.dumps(c, ensure_ascii=False) for c in cases[name]) + "\n]"
        f.write("{" + ",\n".join(map(section, cases)) + "}\n")

    # The words of the texts, before and after normalizing, and the parts of those that
    # the dictionary does not have.
    known = set().union(*(table for table, _ in read_dictionary()))
    needed = set()
    for case in sum(cases.values(), []):
        for word in re.findall(r"\w+(?:'\w+)*", re.sub("[‘’]", "'", (case[0] + " " + case[1]).lower())):
            parts = {word} if word in known else {word[i:j] for i in range(len(word)) for j in range(i + 1, min(len(word), i + 30) + 1)}
            needed |= parts & known
    write_dictionary(os.path.join(OUT, "mini_sea_g2p.bin"), needed)
    print({name: len(cases[name]) for name in cases}, len(needed), "words")


main()
