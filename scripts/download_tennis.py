"""Download Jeff Sackmann ATP/WTA match files (CC BY-NC-SA 4.0) into data/raw.

    python scripts/download_tennis.py --tour atp --from 2010 --to 2025
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

import httpx  # noqa: E402

from app.collectors.tennis_sackmann import download_season  # noqa: E402
from app.core.config import get_settings  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tour", choices=["atp", "wta"], default="atp")
    ap.add_argument("--from", dest="first", type=int, default=2010)
    ap.add_argument("--to", dest="last", type=int, default=2025)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    with httpx.Client(timeout=30, follow_redirects=True) as client:
        for year in range(args.first, args.last + 1):
            try:
                meta = download_season(args.tour, year, get_settings().raw_dir, refresh=args.refresh, client=client)
                print(f"ok   {meta.url} {meta.size_bytes}B")
            except httpx.HTTPError as e:
                print(f"FAIL {year}: {e}")
            time.sleep(0.5)


if __name__ == "__main__":
    main()
