"""Jeff Sackmann's tennis_atp / tennis_wta match files (GitHub).

Licence: CC BY-NC-SA 4.0 (non-commercial; attribute Jeff Sackmann / Tennis Abstract).
Fine for a private research tool; do not redistribute derived data commercially.
"""

from __future__ import annotations

from pathlib import Path

import httpx

from app.collectors.base import RawFileMeta, fetch

SOURCE = "tennis-sackmann"
REPOS = {"atp": "JeffSackmann/tennis_atp", "wta": "JeffSackmann/tennis_wta"}


def season_url(tour: str, year: int) -> str:
    return f"https://raw.githubusercontent.com/{REPOS[tour]}/master/{tour}_matches_{year}.csv"


def download_season(
    tour: str, year: int, raw_dir: Path, *, refresh: bool = False, client: httpx.Client | None = None
) -> RawFileMeta:
    path = raw_dir / SOURCE / tour / f"{tour}_matches_{year}.csv"
    return fetch(SOURCE, season_url(tour, year), path, refresh=refresh, client=client)
