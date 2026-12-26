import json, resource, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SENTENCES = json.loads((ROOT / "moc0/sentences.json").read_text(encoding="utf-8"))
OUT = ROOT / "out"


def peak_mb() -> float:
    """RAM đỉnh của tiến trình. macOS trả về byte, Linux trả về KB."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1e6 if sys.platform == "darwin" else 1e3)
