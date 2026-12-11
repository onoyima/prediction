"""Download free historical football data into data/raw (cached; use --refresh to re-fetch).

Examples:
    python scripts/download_football.py --source football-data --divisions E0 --from 2015 --to 2024
    python scripts/download_football.py --source openfootball --leagues en.1 --from 2015 --to 2024
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

import httpx  # noqa: E402
from app.collectors import football_data_uk, openfootball  # noqa: E402
from app.core.config import get_settings  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["football-data", "openfootball"], default="football-data")
    ap.add_argument("--divisions", nargs="+", default=["E0"])
    ap.add_argument("--leagues", nargs="+", default=["en.1"])
    ap.add_argument("--from", dest="first", type=int, default=2015)
    ap.add_argument("--to", dest="last", type=int, default=2024)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    raw = get_settings().raw_dir
    with httpx.Client(timeout=30, follow_redirects=True) as client:
        for year in range(args.first, args.last + 1):
            items = args.divisions if args.source == "football-data" else args.leagues
            for item in items:
                try:
                    if args.source == "football-data":
                        meta = football_data_uk.download_season(item, year, raw, refresh=args.refresh, client=client)
                    else:
                        meta = openfootball.download_season(item, year, raw, refresh=args.refresh, client=client)
                    print(f"ok   {meta.url} sha256={meta.sha256[:12]} {meta.size_bytes}B")
                except httpx.HTTPError as e:
                    print(f"FAIL {item} {year}: {e}")
                time.sleep(0.5)  # be polite


if __name__ == "__main__":
    main()
