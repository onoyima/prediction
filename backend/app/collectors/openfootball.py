"""openfootball/football.json: public-domain (CC0) results, hosted on GitHub.

Results only (no odds or stats), but freely redistributable. Useful as a
second, independent source to cross-check results and for model research.
"""

from __future__ import annotations

from pathlib import Path

import httpx

from app.collectors.base import RawFileMeta, fetch

SOURCE = "openfootball"
BASE_URL = "https://raw.githubusercontent.com/openfootball/football.json/master"

# league code in football.json -> football-data.co.uk style code
LEAGUES = {"en.1": "E0", "en.2": "E1", "es.1": "SP1", "de.1": "D1", "it.1": "I1", "fr.1": "F1"}


def season_slug(start_year: int) -> str:
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def season_url(league: str, start_year: int) -> str:
    return f"{BASE_URL}/{season_slug(start_year)}/{league}.json"


def download_season(
    league: str, start_year: int, raw_dir: Path, *, refresh: bool = False, client: httpx.Client | None = None
) -> RawFileMeta:
    path = raw_dir / SOURCE / season_slug(start_year) / f"{league}.json"
    return fetch(SOURCE, season_url(league, start_year), path, refresh=refresh, client=client)
