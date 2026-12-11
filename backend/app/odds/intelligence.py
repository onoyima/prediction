"""Bookmaker odds intelligence (blueprint section 11).

All functions work on the canonical long odds frame
(match_id, bookmaker, market, selection, line, decimal_odds, snapshot_type, available_at, ...).

Aggregate "books" (market_avg, market_max) are summaries published by the data
source, not bookmakers you can bet with; they are kept apart from real books.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.odds.margin import devig_power

AGGREGATE_BOOKS = {"market_avg", "market_max"}
SHARP_BOOKS = ("pinnacle",)  # low-margin books whose prices are the best public probability estimate
MARKET_SIZE = {"1x2": 3, "ou": 2, "ah": 2, "h2h": 2, "totals": 2, "spreads": 2}
KEYS = ["match_id", "market", "line_key"]


def _with_line_key(odds: pd.DataFrame) -> pd.DataFrame:
    o = odds.copy()
    # AH lines are stored per side (home -1.5 / away +1.5); key a book by the home-side line.
    home_line = np.where((o["market"] == "ah") & (o["selection"] == "away"), -o["line"], o["line"])
    o["line_key"] = pd.Series(home_line, index=o.index).fillna(-999.0)
    return o


def complete_books(odds: pd.DataFrame) -> pd.DataFrame:
    """Keep only (match, book, snapshot, market, line) groups that price every outcome once."""
    o = _with_line_key(odds)
    size = o["market"].map(MARKET_SIZE).fillna(2)
    grp = ["match_id", "bookmaker", "snapshot_type", "market", "line_key"]
    n = o.groupby(grp)["selection"].transform("nunique")
    cnt = o.groupby(grp)["selection"].transform("size")
    return o[(n == size) & (cnt == size)]


def book_margins(odds: pd.DataFrame) -> pd.DataFrame:
    """Overround per complete book (1.05 = 5% margin)."""
    o = complete_books(odds)
    o = o[o["bookmaker"] != "market_max"]
    g = o.groupby(["match_id", "bookmaker", "snapshot_type", "market", "line_key"])["decimal_odds"]
    return g.apply(lambda s: float((1 / s).sum())).rename("overround").reset_index()


def consensus(odds: pd.DataFrame, snapshot: str = "closing", prefer=SHARP_BOOKS + ("market_avg",)) -> pd.DataFrame:
    """Margin-free probability per selection: the first preferred book that has a complete market,
    otherwise the mean of de-margined probabilities across all real books."""
    o = complete_books(odds[odds["snapshot_type"] == snapshot])
    rows = []
    for (mid, market, lk), g in o.groupby(KEYS):
        chosen = None
        for bk in prefer:
            b = g[g["bookmaker"] == bk]
            if len(b):
                probs = devig_power(b["decimal_odds"].to_numpy())
                chosen = (bk, dict(zip(b["selection"], probs)))
                break
        if chosen is None:
            real = g[~g["bookmaker"].isin(AGGREGATE_BOOKS)]
            if real.empty:
                continue
            per_book = [
                dict(zip(b["selection"], devig_power(b["decimal_odds"].to_numpy())))
                for _, b in real.groupby("bookmaker")
            ]
            chosen = ("mean_of_books", pd.DataFrame(per_book).mean().to_dict())
        src, probs = chosen
        for sel, p in probs.items():
            rows.append(
                {
                    "match_id": mid,
                    "market": market,
                    "line_key": lk,
                    "selection": sel,
                    "consensus_probability": float(p),
                    "consensus_source": src,
                    "snapshot_type": snapshot,
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            "match_id",
            "market",
            "line_key",
            "selection",
            "consensus_probability",
            "consensus_source",
            "snapshot_type",
        ],
    )


def best_prices(odds: pd.DataFrame, snapshot: str = "pre_match") -> pd.DataFrame:
    """Highest available price per selection among real books, with the book offering it."""
    o = _with_line_key(odds)
    o = o[(o["snapshot_type"] == snapshot) & ~o["bookmaker"].isin(AGGREGATE_BOOKS)]
    if o.empty:
        return pd.DataFrame(columns=KEYS + ["selection", "best_odds", "best_bookmaker", "n_books"])
    idx = o.groupby(KEYS + ["selection"])["decimal_odds"].idxmax()
    best = o.loc[idx, KEYS + ["selection", "decimal_odds", "bookmaker"]]
    best = best.rename(columns={"decimal_odds": "best_odds", "bookmaker": "best_bookmaker"})
    n = o.groupby(KEYS + ["selection"])["bookmaker"].nunique().rename("n_books").reset_index()
    return best.merge(n, on=KEYS + ["selection"]).reset_index(drop=True)


def movement(odds: pd.DataFrame, threshold: float = 0.04) -> pd.DataFrame:
    """Change in consensus probability from pre-match to closing. |delta| >= threshold is flagged."""
    pre = consensus(odds, "pre_match").drop(columns="snapshot_type")
    close = consensus(odds, "closing").drop(columns="snapshot_type")
    m = pre.merge(close, on=KEYS + ["selection"], suffixes=("_pre", "_close"))
    m["delta"] = m["consensus_probability_close"] - m["consensus_probability_pre"]
    m["significant_move"] = m["delta"].abs() >= threshold
    return m


def value_table(model: pd.DataFrame, odds: pd.DataFrame, snapshot: str = "pre_match") -> pd.DataFrame:
    """Join model probabilities (match_id, market, selection, line, probability) with prices.

    ev_best  = expected value at the best available price
    edge     = model probability minus the margin-free market probability
    """
    mdl = model.copy()
    mdl["line_key"] = mdl["line"].fillna(-999.0)
    v = mdl.merge(best_prices(odds, snapshot), on=KEYS + ["selection"], how="inner")
    v = v.merge(consensus(odds, snapshot).drop(columns="snapshot_type"), on=KEYS + ["selection"], how="left")
    v["ev_best"] = v["probability"] * v["best_odds"] - 1
    v["edge"] = v["probability"] - v["consensus_probability"]
    return v


def closing_line_value(taken_odds, closing_fair_probability) -> np.ndarray:
    """Expected value of a bet judged by the closing line: taken_odds * p_close - 1.

    Consistently positive CLV is the most reliable early sign of a real edge; it
    needs far fewer bets to detect than profit does.
    """
    return np.asarray(taken_odds, float) * np.asarray(closing_fair_probability, float) - 1
