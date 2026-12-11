"""Parse openfootball football.json files into the canonical matches frame."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from app.collectors.openfootball import LEAGUES
from app.processors.canonical import MATCH_COLUMNS, make_match_id
from app.processors.football_data_uk import MATCH_DURATION

SOURCE = "openfootball"
LEAGUE_TZ = {
    "en": "Europe/London",
    "es": "Europe/Madrid",
    "de": "Europe/Berlin",
    "it": "Europe/Rome",
    "fr": "Europe/Paris",
}


def parse_matches(payload: dict, league: str, season: str) -> pd.DataFrame:
    tz = LEAGUE_TZ.get(league.split(".")[0], "UTC")
    competition = LEAGUES.get(league, league)
    rows = []
    for m in payload.get("matches", []):
        ft = (m.get("score") or {}).get("ft")
        if not ft or len(ft) != 2 or ft[0] is None:
            continue  # not played / postponed
        ht = (m.get("score") or {}).get("ht") or [np.nan, np.nan]
        time = m.get("time")
        known = bool(time) and len(str(time)) >= 4
        local = pd.Timestamp(f"{m['date']} {time if known else '00:00'}")
        kickoff = local.tz_localize(tz, nonexistent="shift_forward", ambiguous=False).tz_convert("UTC")
        rows.append(
            {
                "source": SOURCE,
                "competition": competition,
                "season": season,
                "kickoff_at": kickoff,
                "kickoff_time_known": known,
                "home_team": m["team1"].strip(),
                "away_team": m["team2"].strip(),
                "fthg": int(ft[0]),
                "ftag": int(ft[1]),
                "hthg": ht[0],
                "htag": ht[1],
                "result_available_at": kickoff + MATCH_DURATION
                if known
                else (local.normalize() + pd.Timedelta(days=1)).tz_localize(tz).tz_convert("UTC"),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=MATCH_COLUMNS)
    df["match_id"] = [
        make_match_id(c, season, k.strftime("%Y-%m-%d"), h, a)
        for c, k, h, a in zip(df["competition"], df["kickoff_at"], df["home_team"], df["away_team"])
    ]
    df["kickoff_at"] = pd.to_datetime(df["kickoff_at"], utc=True)
    df["result_available_at"] = pd.to_datetime(df["result_available_at"], utc=True)
    return df[MATCH_COLUMNS]


def load_file(path: Path, league: str, season: str) -> pd.DataFrame:
    return parse_matches(json.loads(Path(path).read_text(encoding="utf-8")), league, season)
