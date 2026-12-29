"""Download the state-year smoking panel. Run from the repo root: python data/download.py"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prop99.config import load_config  # noqa: E402
from prop99.data import download  # noqa: E402

if __name__ == "__main__":
    path = download(load_config())
    print(f"saved {path} ({path.stat().st_size:,} bytes)")
