# Writes into chunks.json how VieNeu-TTS 3.9.2 cuts its texts, run with Python 3 and the
# packages sea-g2p 0.13.1 and numpy as
#     python chunks.py VIENEU
# VIENEU is the folder with vieneu_utils of the package vieneu 3.9.2. The texts are read
# from chunks.json, so add a text there, with two empty lists for the answer, to have it
# answered.
import importlib.metadata, json, os, sys

assert importlib.metadata.version("sea-g2p") == "0.13.1"
sys.path.insert(0, sys.argv[1])
from vieneu_utils.phonemize_text import normalize_to_chunks_v3_with_gaps

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chunks.json")
with open(path, encoding="utf-8") as f:
    texts = [case[0] for case in json.load(f)]
cases = [[text, *normalize_to_chunks_v3_with_gaps(text)] for text in texts]
with open(path, "w", encoding="utf-8") as f:
    f.write("[\n" + ",\n".join(json.dumps(case, ensure_ascii=False) for case in cases) + "\n]\n")
print(len(cases), "texts")
