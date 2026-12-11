"""Validate cached football-data.co.uk files and load them into the database.

    python scripts/ingest_football.py --divisions E0 --from 2015 --to 2024

Uses DATABASE_URL (PostgreSQL via docker-compose, or SQLite by default).
Re-running is safe: existing fixtures and odds rows are skipped.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.collectors import football_data_uk as fd_collect  # noqa: E402
from app.collectors.base import read_meta  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.database.repository import load_matches, load_odds  # noqa: E402
from app.database.session import get_engine, init_db  # noqa: E402
from app.processors import football_data_uk as fd  # noqa: E402
from app.processors.validation import validate_matches, validate_odds  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--divisions", nargs="+", default=["E0"])
    ap.add_argument("--from", dest="first", type=int, default=2015)
    ap.add_argument("--to", dest="last", type=int, default=2024)
    args = ap.parse_args()
    settings = get_settings()
    engine = get_engine()
    init_db(engine)
    for div in args.divisions:
        for year in range(args.first, args.last + 1):
            code = fd_collect.season_code(year)
            path = settings.raw_dir / fd_collect.SOURCE / code / f"{div}.csv"
            if not path.exists():
                print(f"skip {path} (run scripts/download_football.py first)")
                continue
            matches, odds = fd.load_file(path, code)
            matches, rep_m = validate_matches(matches)
            odds, rep_o = validate_odds(odds, matches)
            with Session(engine) as session:
                ids = load_matches(
                    session,
                    matches,
                    source_code=fd_collect.SOURCE,
                    raw_meta=read_meta(path),
                    competition_names=fd_collect.DIVISIONS,
                )
                n_odds = load_odds(session, odds, ids, source_code=fd_collect.SOURCE)
                session.commit()
            print(f"{div} {code}: {rep_m.summary()} | odds inserted {n_odds} | {rep_o.summary()}")


if __name__ == "__main__":
    main()
