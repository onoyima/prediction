"""Sequential (walk-forward) evaluation for the tennis engine.

Elo is updated after each match, so every prediction only uses earlier results.
Only completed matches (no retirements/walkovers) are scored.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from models.tennis.elo import TennisElo, run_sequential
from models.tennis.sets import set_markets, settle

from app.evaluation import metrics


def predict_markets(matches: pd.DataFrame, test_from, model: TennisElo | None = None) -> pd.DataFrame:
    seq = run_sequential(matches, model)
    t = pd.Timestamp(test_from)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    seq = seq[(seq["start_at"] >= t) & seq["completed"]]
    rows = []
    for r in seq.itertuples(index=False):
        for mp in set_markets(r.p1_prob, int(r.best_of)):
            if mp["market"] == "first_set" and r.p1_first_set is None:
                continue
            rows.append(
                {
                    "match_id": r.match_id,
                    "kickoff_at": r.start_at,
                    "as_of": r.start_at,
                    "surface": r.surface,
                    "level": r.level,
                    "home_team": r.p1_name,
                    "away_team": r.p2_name,
                    **mp,
                    "outcome": settle(mp["market"], mp["selection"], mp["line"], r.p1_sets, r.p2_sets, r.p1_first_set),
                    "n_home": r.p1_n,
                    "n_away": r.p2_n,
                    "p1_rank": r.p1_rank,
                    "p2_rank": r.p2_rank,
                    "unpredictable": False,
                }
            )
    return pd.DataFrame(rows)


def summary(p: pd.DataFrame) -> dict:
    w = p[(p["market"] == "match_winner") & (p["selection"] == "p1")]
    y = w["outcome"].astype(float).to_numpy()
    res = {
        "matches": int(len(w)),
        "match_winner": {
            "brier": metrics.brier(w["probability"], y),
            "log_loss": metrics.log_loss(w["probability"], y),
            "accuracy": float(((w["probability"] > 0.5) == (y == 1)).mean()),
            "ece": metrics.expected_calibration_error(w["probability"], y),
        },
    }
    ranked = w.dropna(subset=["p1_rank", "p2_rank"])
    if len(ranked):
        better = (ranked["p1_rank"] < ranked["p2_rank"]).to_numpy()
        res["baseline_higher_ranked_wins_accuracy"] = float((better == ranked["outcome"].astype(bool)).mean())
        res["baseline_n"] = int(len(ranked))
    by_surface = {}
    for s, g in w.groupby("surface"):
        yy = g["outcome"].astype(float)
        by_surface[s] = {
            "n": int(len(g)),
            "brier": metrics.brier(g["probability"], yy),
            "accuracy": float(((g["probability"] > 0.5) == (yy == 1)).mean()),
        }
    res["by_surface"] = by_surface
    fs = p[(p["market"] == "first_set") & (p["selection"] == "p1")]
    if len(fs):
        res["first_set"] = {"n": int(len(fs)), "brier": metrics.brier(fs["probability"], fs["outcome"].astype(float))}
    ts = p[(p["market"] == "total_sets") & (p["selection"] == "over")]
    if len(ts):
        res["total_sets_over"] = {
            "n": int(len(ts)),
            "brier": metrics.brier(ts["probability"], ts["outcome"].astype(float)),
            "ece": metrics.expected_calibration_error(ts["probability"], ts["outcome"].astype(float)),
        }
    return res


def simulate_tour(n_players: int = 60, years: int = 4, seed: int = 0) -> pd.DataFrame:
    """Synthetic tour with known skills; used by tests and as a smoke-test dataset."""
    rng = np.random.default_rng(seed)
    skill = rng.normal(0, 1, n_players)
    surf_adj = {s: rng.normal(0, 0.3, n_players) for s in ("Hard", "Clay", "Grass")}
    rows = []
    t0 = pd.Timestamp("2018-01-01", tz="UTC")
    week = 0
    for _ in range(years * 40):
        surface = rng.choice(["Hard", "Clay", "Grass"], p=[0.55, 0.3, 0.15])
        players = rng.choice(n_players, min(32, 2 ** int(np.log2(n_players))), replace=False)
        best_of = 5 if week % 10 == 0 else 3
        rnd = 0
        while len(players) > 1:
            nxt = []
            for a, b in zip(players[::2], players[1::2]):
                d = (skill[a] + surf_adj[surface][a]) - (skill[b] + surf_adj[surface][b])
                s = 1 / (1 + np.exp(-0.9 * d))
                need = 3 if best_of == 5 else 2
                wa = wb = 0
                first = None
                while wa < need and wb < need:
                    won = rng.random() < s
                    first = won if first is None else first
                    wa, wb = wa + won, wb + (not won)
                lo, hi = (a, b) if a < b else (b, a)
                p1_won = (wa > wb) == (lo == a)
                p1s, p2s = (wa, wb) if lo == a else (wb, wa)
                rows.append(
                    {
                        "match_id": f"s{len(rows)}",
                        "tour": "sim",
                        "tourney_id": f"t{week}",
                        "tourney_name": f"T{week}",
                        "level": "G" if best_of == 5 else "A",
                        "surface": surface,
                        "best_of": best_of,
                        "round": f"R{rnd}",
                        "round_order": rnd,
                        "start_at": t0 + pd.Timedelta(days=7 * week + rnd),
                        "p1_id": int(lo),
                        "p1_name": f"P{lo}",
                        "p2_id": int(hi),
                        "p2_name": f"P{hi}",
                        "p1_rank": float(np.argsort(np.argsort(-skill))[lo] + 1),
                        "p2_rank": float(np.argsort(np.argsort(-skill))[hi] + 1),
                        "p1_won": bool(p1_won),
                        "score": "",
                        "p1_sets": p1s,
                        "p2_sets": p2s,
                        "total_games": 0,
                        "completed": True,
                        "p1_first_set": bool(first if lo == a else not first),
                        "result_available_at": t0 + pd.Timedelta(days=7 * week + rnd + 1),
                    }
                )
                nxt.append(a if wa > wb else b)
            players = np.array(nxt)
            rnd += 1
        week += 1
    return pd.DataFrame(rows)
