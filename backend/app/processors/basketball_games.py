"""Canonical basketball game frame from a generic CSV.

No free, licence-clean bulk NBA feed is wired yet, so the loader accepts any CSV
with these columns (names are case-insensitive; extra columns are ignored):

    date, home_team, away_team, home_points, away_points
    optional: tipoff_time (UTC HH:MM), season, spread_line (home handicap, e.g. -5.5),
              total_line, home_odds, away_odds  (decimal, pre-game)

Kaggle NBA exports, API-SPORTS basketball and The Odds API history can all be
mapped to this shape.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

GAME_COLUMNS = [
    "match_id",
    "season",
    "tipoff_at",
    "home_team",
    "away_team",
    "home_points",
    "away_points",
    "spread_line",
    "total_line",
    "home_odds",
    "away_odds",
    "result_available_at",
]


def season_of(ts: pd.Timestamp) -> str:
    """NBA seasons straddle years: games from August onwards belong to the season starting that year."""
    y = ts.year if ts.month >= 8 else ts.year - 1
    return f"{y}-{(y + 1) % 100:02d}"


def parse_games(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={c: c.strip().lower() for c in df.columns})
    df = df.dropna(subset=["date", "home_team", "away_team", "home_points", "away_points"]).copy()
    day = pd.to_datetime(df["date"], utc=True, errors="coerce")
    if "tipoff_time" in df:
        tip = pd.to_datetime(
            day.dt.strftime("%Y-%m-%d") + " " + df["tipoff_time"].fillna("00:00").astype(str), utc=True, errors="coerce"
        )
        known = df["tipoff_time"].notna()
    else:
        tip, known = day, pd.Series(False, index=df.index)
    out = pd.DataFrame(
        {
            "tipoff_at": tip,
            "home_team": df["home_team"].astype(str).str.strip(),
            "away_team": df["away_team"].astype(str).str.strip(),
            "home_points": pd.to_numeric(df["home_points"], errors="coerce"),
            "away_points": pd.to_numeric(df["away_points"], errors="coerce"),
        },
        index=df.index,
    )
    for col in ("spread_line", "total_line", "home_odds", "away_odds"):
        out[col] = pd.to_numeric(df[col], errors="coerce") if col in df else np.nan
    out = out.dropna(subset=["tipoff_at", "home_points", "away_points"])
    out["season"] = df["season"].astype(str) if "season" in df else out["tipoff_at"].map(season_of)
    out["result_available_at"] = np.where(
        known.loc[out.index],
        out["tipoff_at"] + pd.Timedelta(hours=3),
        out["tipoff_at"].dt.normalize() + pd.Timedelta(days=1, hours=12),
    )
    out["result_available_at"] = pd.to_datetime(out["result_available_at"], utc=True)
    out["match_id"] = [
        hashlib.sha1(f"{t.date()}|{h}|{a}".encode()).hexdigest()[:16]
        for t, h, a in zip(out["tipoff_at"], out["home_team"], out["away_team"])
    ]
    out = out[out["home_team"] != out["away_team"]].drop_duplicates("match_id")
    return out.sort_values("tipoff_at").reset_index(drop=True)[GAME_COLUMNS]


def load_csv(path: Path) -> pd.DataFrame:
    return parse_games(pd.read_csv(path))
