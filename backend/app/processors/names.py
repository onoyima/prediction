"""Team / player name normalisation for linking records across sources."""

from __future__ import annotations

import re
import unicodedata

import pandas as pd

_DROP = re.compile(r"\b(fc|afc|cf|sc|ac|fk|sk|club|de|calcio|football|the)\b")
ALIASES = {
    "man united": "manchester united",
    "man utd": "manchester united",
    "man city": "manchester city",
    "nottm forest": "nottingham forest",
    "nott m forest": "nottingham forest",
    "spurs": "tottenham",
    "tottenham hotspur": "tottenham",
    "wolves": "wolverhampton",
    "wolverhampton wanderers": "wolverhampton",
    "brighton hove albion": "brighton",
    "brighton and hove albion": "brighton",
    "west ham united": "west ham",
    "newcastle united": "newcastle",
    "leeds united": "leeds",
    "sheffield united": "sheffield utd",
    "luton town": "luton",
    "ipswich town": "ipswich",
    "leicester city": "leicester",
    "norwich city": "norwich",
    "cardiff city": "cardiff",
    "swansea city": "swansea",
    "stoke city": "stoke",
    "hull city": "hull",
    "afc bournemouth": "bournemouth",
    "west bromwich albion": "west brom",
    "huddersfield town": "huddersfield",
}


def normalise(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    s = s.replace("&", " and ").replace("'", " ")
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = ALIASES.get(s, s)
    s = _DROP.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return ALIASES.get(s, s)


def link_events(events: pd.DataFrame, matches: pd.DataFrame, max_hours: float = 36) -> pd.DataFrame:
    """Map provider events (event_id, commence_at, home_team, away_team) to canonical match_ids."""
    e = events.assign(h=events["home_team"].map(normalise), a=events["away_team"].map(normalise))
    m = matches.assign(h=matches["home_team"].map(normalise), a=matches["away_team"].map(normalise))
    j = e.merge(m[["match_id", "kickoff_at", "h", "a"]], on=["h", "a"])
    j = j[(j["kickoff_at"] - j["commence_at"]).abs() <= pd.Timedelta(hours=max_hours)]
    return j[["event_id", "match_id"]].drop_duplicates("event_id")
