"""Parse Sackmann match CSVs into a canonical tennis frame.

Timing: the files only give the tournament start date. Each match gets an
estimated date from its round (spread across 7 days, or 14 for Grand Slams), and
matches are processed in (tournament date, round) order. Rankings in the file
are as of the tournament start, so they are pre-match information.

Players are put in a fixed order (p1 = lower player id) so the label does not
leak who won.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROUND_ORDER = {
    "Q1": 0,
    "Q2": 1,
    "Q3": 2,
    "R128": 3,
    "R64": 4,
    "R32": 5,
    "R16": 6,
    "QF": 7,
    "SF": 8,
    "F": 9,
    "RR": 6,
    "BR": 8,
    "ER": 3,
}
SET_RE = re.compile(r"(\d+)-(\d+)(?:\(\d+\))?")

COLUMNS = [
    "match_id",
    "tour",
    "tourney_id",
    "tourney_name",
    "level",
    "surface",
    "best_of",
    "round",
    "round_order",
    "start_at",
    "p1_id",
    "p1_name",
    "p2_id",
    "p2_name",
    "p1_rank",
    "p2_rank",
    "p1_won",
    "score",
    "p1_sets",
    "p2_sets",
    "total_games",
    "completed",
    "p1_first_set",
    "result_available_at",
]


def parse_score(score: str) -> tuple[int, int, int, bool, bool | None]:
    """(winner sets, loser sets, total games, completed, winner won first set).

    Retirements and walkovers are marked not completed."""
    s = str(score or "")
    completed = not any(t in s.upper() for t in ("RET", "W/O", "DEF", "ABD", "UNFINISHED"))
    w = lft = games = 0
    sets = SET_RE.findall(s)
    first = None if not sets else int(sets[0][0]) > int(sets[0][1])
    for a, b in sets:
        a, b = int(a), int(b)
        games += a + b
        if a > b:
            w += 1
        elif b > a:
            lft += 1
    return w, lft, games, completed and (w + lft) > 0, first


def parse_matches(df: pd.DataFrame, tour: str) -> pd.DataFrame:
    df = df.dropna(subset=["tourney_date", "winner_id", "loser_id"]).copy()
    start = pd.to_datetime(df["tourney_date"].astype(int).astype(str), format="%Y%m%d", utc=True)
    ro = df["round"].map(ROUND_ORDER).fillna(5).astype(int)
    span = np.where(df["tourney_level"].eq("G"), 13, 6)
    est = start + pd.to_timedelta(np.round(ro / 9 * span), unit="D")
    parsed = df["score"].map(parse_score)
    w_sets = parsed.map(lambda t: t[0])
    l_sets = parsed.map(lambda t: t[1])
    swap = df["winner_id"].astype(int) > df["loser_id"].astype(int)  # p1 = lower id

    def pick(wcol, lcol):
        return np.where(swap, df[lcol], df[wcol])

    out = pd.DataFrame(
        {
            "tour": tour,
            "tourney_id": df["tourney_id"].astype(str),
            "tourney_name": df["tourney_name"].astype(str),
            "level": df["tourney_level"].astype(str),
            "surface": df["surface"].fillna("Unknown").astype(str),
            "best_of": pd.to_numeric(df["best_of"], errors="coerce").fillna(3).astype(int),
            "round": df["round"].astype(str),
            "round_order": ro,
            "start_at": est,
            "p1_id": pick("winner_id", "loser_id").astype(int),
            "p1_name": pick("winner_name", "loser_name"),
            "p2_id": np.where(swap, df["winner_id"], df["loser_id"]).astype(int),
            "p2_name": np.where(swap, df["winner_name"], df["loser_name"]),
            "p1_rank": pd.to_numeric(pd.Series(pick("winner_rank", "loser_rank"), index=df.index), errors="coerce"),
            "p2_rank": pd.to_numeric(
                pd.Series(np.where(swap, df["winner_rank"], df["loser_rank"]), index=df.index), errors="coerce"
            ),
            "p1_won": ~swap,
            "score": df["score"].astype(str),
            "p1_sets": np.where(swap, l_sets, w_sets),
            "p2_sets": np.where(swap, w_sets, l_sets),
            "total_games": parsed.map(lambda t: t[2]),
            "completed": parsed.map(lambda t: t[3]),
            "p1_first_set": [None if t[4] is None else (t[4] if not sw else not t[4]) for t, sw in zip(parsed, swap)],
        },
        index=df.index,
    )
    # result conservatively known at the end of the estimated match day
    out["result_available_at"] = out["start_at"] + pd.Timedelta(days=1)
    out["match_id"] = [
        hashlib.sha1(f"{tour}|{t}|{r}|{a}|{b}".encode()).hexdigest()[:16]
        for t, r, a, b in zip(out["tourney_id"], out["round"], out["p1_id"], out["p2_id"])
    ]
    out = out.drop_duplicates("match_id")
    return out.sort_values(["start_at", "tourney_id", "round_order"]).reset_index(drop=True)[COLUMNS]


def load_files(paths: list[Path], tour: str) -> pd.DataFrame:
    frames = [parse_matches(pd.read_csv(p, low_memory=False), tour) for p in paths if Path(p).exists()]
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.concat(frames, ignore_index=True).drop_duplicates("match_id")
    return df.sort_values(["start_at", "tourney_id", "round_order"]).reset_index(drop=True)
