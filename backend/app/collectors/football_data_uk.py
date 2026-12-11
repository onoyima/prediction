"""football-data.co.uk: free historical results, match stats and bookmaker odds.

Coverage (per the site's notes): ~22 European divisions, results back to the
1990s, betting odds from ~2000, closing odds (columns ending ``C...``) from
the 2019/20 season. Odds labelled "pre-closing" were collected on Friday
afternoons for weekend games and Tuesday afternoons for midweek games.

The site is free for personal research; check its terms before any other use.
Do not hammer it: files are cached locally and only re-fetched on request.
"""

from __future__ import annotations

from pathlib import Path

import httpx

from app.collectors.base import RawFileMeta, fetch

SOURCE = "football-data.co.uk"
BASE_URL = "https://www.football-data.co.uk/mmz4281"

# Division codes used by the site.
DIVISIONS: dict[str, str] = {
    "E0": "England Premier League",
    "E1": "England Championship",
    "SP1": "Spain La Liga",
    "D1": "Germany Bundesliga",
    "I1": "Italy Serie A",
    "F1": "France Ligue 1",
    "N1": "Netherlands Eredivisie",
    "P1": "Portugal Primeira Liga",
}


def season_code(start_year: int) -> str:
    """2023 -> '2324' (the 2023/24 season)."""
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def season_url(division: str, start_year: int) -> str:
    return f"{BASE_URL}/{season_code(start_year)}/{division}.csv"


def download_season(
    division: str,
    start_year: int,
    raw_dir: Path,
    *,
    refresh: bool = False,
    client: httpx.Client | None = None,
) -> RawFileMeta:
    path = raw_dir / SOURCE / season_code(start_year) / f"{division}.csv"
    return fetch(SOURCE, season_url(division, start_year), path, refresh=refresh, client=client)


def download_range(
    divisions: list[str], first_year: int, last_year: int, raw_dir: Path, *, refresh: bool = False
) -> list[RawFileMeta]:
    metas = []
    with httpx.Client(timeout=30, follow_redirects=True) as client:
        for div in divisions:
            for year in range(first_year, last_year + 1):
                metas.append(download_season(div, year, raw_dir, refresh=refresh, client=client))
    return metas
