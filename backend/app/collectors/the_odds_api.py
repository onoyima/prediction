"""The Odds API (https://the-odds-api.com): licensed live pre-match odds with timestamps.

Needs ODDS_API_KEY (free tier: limited monthly credits; each call costs
markets x regions credits). Snapshots are saved raw so the odds history can be
rebuilt, and every price keeps the bookmaker's own ``last_update`` time as
``available_at`` (an exact time, unlike the historical CSVs).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pandas as pd

from app.collectors.base import RawFileMeta, store_raw
from app.processors.canonical import ODDS_COLUMNS

SOURCE = "the-odds-api"
BASE_URL = "https://api.the-odds-api.com/v4"
SPORT_KEYS = {
    "E0": "soccer_epl",
    "SP1": "soccer_spain_la_liga",
    "D1": "soccer_germany_bundesliga",
    "I1": "soccer_italy_serie_a",
    "F1": "soccer_france_ligue_one",
    "NBA": "basketball_nba",
    "ATP": "tennis_atp",  # tennis keys are per tournament in practice, e.g. tennis_atp_wimbledon
}
# The Odds API market -> canonical market
MARKET_MAP = {"h2h": "1x2", "totals": "ou", "spreads": "ah"}


def fetch_odds(
    sport_key: str,
    raw_dir: Path,
    api_key: str,
    *,
    regions: str = "uk,eu",
    markets: str = "h2h,totals",
    client: httpx.Client | None = None,
) -> tuple[RawFileMeta, dict]:
    """One snapshot of current odds. Returns the raw-file metadata and quota headers."""
    url = f"{BASE_URL}/sports/{sport_key}/odds"
    params = {"apiKey": api_key, "regions": regions, "markets": markets, "oddsFormat": "decimal"}
    owns = client is None
    client = client or httpx.Client(timeout=30)
    try:
        resp = client.get(url, params=params)
        resp.raise_for_status()
    finally:
        if owns:
            client.close()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = raw_dir / SOURCE / sport_key / f"{stamp}.json"
    # never store the key: record the URL without query parameters
    meta = store_raw(SOURCE, f"{url}?regions={regions}&markets={markets}", resp.content, path)
    quota = {k: resp.headers.get(k) for k in ("x-requests-remaining", "x-requests-used")}
    return meta, quota


def parse_events(payload: list[dict], *, two_way_sport: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (events, odds). ``odds.match_id`` is the provider event id until linked to a fixture."""
    events, rows = [], []
    for ev in payload:
        commence = pd.Timestamp(ev["commence_time"]).tz_convert("UTC")
        home, away = ev["home_team"], ev["away_team"]
        events.append(
            {
                "event_id": ev["id"],
                "sport_key": ev.get("sport_key"),
                "commence_at": commence,
                "home_team": home,
                "away_team": away,
            }
        )
        for bk in ev.get("bookmakers", []):
            for mk in bk.get("markets", []):
                market = MARKET_MAP.get(mk["key"])
                if market is None:
                    continue
                if market == "1x2" and two_way_sport:
                    market = "h2h"
                updated = pd.Timestamp(mk.get("last_update") or bk.get("last_update")).tz_convert("UTC")
                for oc in mk.get("outcomes", []):
                    name = oc["name"]
                    if market in ("1x2", "h2h", "ah"):
                        sel = "home" if name == home else "away" if name == away else "draw"
                    else:
                        sel = name.lower()  # Over / Under
                    rows.append(
                        {
                            "match_id": ev["id"],
                            "bookmaker": bk["key"],
                            "market": market,
                            "selection": sel,
                            "line": oc.get("point"),
                            "decimal_odds": float(oc["price"]),
                            "snapshot_type": "pre_match" if updated < commence else "live",
                            "available_at": updated,
                            "available_at_estimated": False,
                        }
                    )
    odds = pd.DataFrame(rows, columns=ODDS_COLUMNS)
    return pd.DataFrame(events), odds


def load_snapshot(path: Path, **kw) -> tuple[pd.DataFrame, pd.DataFrame]:
    return parse_events(json.loads(Path(path).read_text()), **kw)
