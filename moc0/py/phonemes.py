"""Chuỗi âm chuẩn từ sea-g2p bản Python, cho Go so lại."""
import json
from pathlib import Path
import sea_g2p
from vieneu_utils.phonemize_text import phonemize_text
from common import OUT, SENTENCES

OUT.mkdir(exist_ok=True)
json.dump([{"text": s["text"], "phonemes": phonemize_text(s["text"])} for s in SENTENCES],
          open(OUT / "phonemes.json", "w"), ensure_ascii=False)
print(next(Path(sea_g2p.__file__).parent.rglob("sea_g2p.bin")))
