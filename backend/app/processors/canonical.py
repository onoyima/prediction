"""Canonical in-memory formats shared by all football sources.

``matches`` DataFrame (one row per match):
    match_id, source, competition, season, kickoff_at (UTC, tz-aware),
    kickoff_time_known, home_team, away_team, fthg, ftag, hthg, htag,
    result_available_at, plus optional post-match stat columns (STAT_COLUMNS).

``odds`` DataFrame (long format, one row per price):
    match_id, bookmaker, market, selection, line, decimal_odds,
    snapshot_type, available_at, available_at_estimated
"""

from __future__ import annotations

import hashlib

MATCH_COLUMNS = [
    "match_id",
    "source",
    "competition",
    "season",
    "kickoff_at",
    "kickoff_time_known",
    "home_team",
    "away_team",
    "fthg",
    "ftag",
    "hthg",
    "htag",
    "result_available_at",
]

# canonical stat name -> (home column, away column) in football-data.co.uk files
STAT_COLUMNS = {
    "shots": ("HS", "AS"),
    "shots_on_target": ("HST", "AST"),
    "corners": ("HC", "AC"),
    "fouls": ("HF", "AF"),
    "yellow": ("HY", "AY"),
    "red": ("HR", "AR"),
}

ODDS_COLUMNS = [
    "match_id",
    "bookmaker",
    "market",
    "selection",
    "line",
    "decimal_odds",
    "snapshot_type",
    "available_at",
    "available_at_estimated",
]


def make_match_id(competition: str, season: str, date_iso: str, home: str, away: str) -> str:
    key = f"{competition}|{season}|{date_iso}|{home}|{away}"
    return hashlib.sha1(key.encode()).hexdigest()[:16]
