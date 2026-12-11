"""Walk-forward evaluation for basketball: points ratings refit weekly, Elo run sequentially."""

from __future__ import annotations

import numpy as np
import pandas as pd
from models.basketball.elo import BasketballElo, run_sequential
from models.basketball.ratings import PointsRatings, settle

from app.evaluation import metrics
from app.features.asof import to_utc


def walk_forward(
    games: pd.DataFrame, test_from, *, window_days: int = 400, step_days: int = 7, min_games: int = 150
) -> pd.DataFrame:
    games = games.sort_values("tipoff_at").reset_index(drop=True)
    elo = run_sequential(games, BasketballElo()).set_index("match_id")
    t = to_utc(test_from)
    end = games["tipoff_at"].max() + pd.Timedelta(seconds=1)
    rows = []
    while t < end:
        block = games[(games["tipoff_at"] >= t) & (games["tipoff_at"] < t + pd.Timedelta(days=step_days))]
        train = games[(games["result_available_at"] <= t) & (games["tipoff_at"] >= t - pd.Timedelta(days=window_days))]
        if len(block) and len(train) >= min_games:
            model = PointsRatings().fit(train, reference_time=t)
            for g in block.itertuples(index=False):
                if not (model.knows(g.home_team) and model.knows(g.away_team)):
                    continue
                mk, exp = model.markets(g.home_team, g.away_team, g.spread_line, g.total_line)
                e = elo.loc[g.match_id]
                for m in mk:
                    rows.append(
                        {
                            "match_id": g.match_id,
                            "kickoff_at": g.tipoff_at,
                            "as_of": t,
                            "model": "points",
                            "home_team": g.home_team,
                            "away_team": g.away_team,
                            **m,
                            "outcome": settle(m["market"], m["selection"], m["line"], g.home_points, g.away_points),
                            "n_home": model.n_games_[g.home_team],
                            "n_away": model.n_games_[g.away_team],
                            "unpredictable": False,
                            **exp,
                            "actual_margin": g.home_points - g.away_points,
                            "actual_total": g.home_points + g.away_points,
                        }
                    )
                for sel, p in (("home", e["elo_home_prob"]), ("away", 1 - e["elo_home_prob"])):
                    rows.append(
                        {
                            "match_id": g.match_id,
                            "kickoff_at": g.tipoff_at,
                            "as_of": t,
                            "model": "elo",
                            "home_team": g.home_team,
                            "away_team": g.away_team,
                            "market": "h2h",
                            "selection": sel,
                            "line": None,
                            "probability": float(p),
                            "outcome": settle("h2h", sel, None, g.home_points, g.away_points),
                            "n_home": int(e["n_home"]),
                            "n_away": int(e["n_away"]),
                            "unpredictable": False,
                        }
                    )
        t += pd.Timedelta(days=step_days)
    return pd.DataFrame(rows)


def summary(p: pd.DataFrame) -> dict:
    res = {}
    for model, g in p[(p["market"] == "h2h") & (p["selection"] == "home")].groupby("model"):
        y = g["outcome"].astype(float)
        res[f"winner_{model}"] = {
            "n": int(len(g)),
            "brier": metrics.brier(g["probability"], y),
            "log_loss": metrics.log_loss(g["probability"], y),
            "accuracy": float(((g["probability"] > 0.5) == (y == 1)).mean()),
            "ece": metrics.expected_calibration_error(g["probability"], y),
        }
    pts = p[(p["model"] == "points") & (p["market"] == "h2h") & (p["selection"] == "home")]
    if len(pts):
        res["margin_mae"] = float(np.mean(np.abs(pts["exp_margin"] - pts["actual_margin"])))
        res["total_mae"] = float(np.mean(np.abs(pts["exp_total"] - pts["actual_total"])))
    for market, sel in (("spread", "home"), ("total", "over")):
        s = p[(p["market"] == market) & (p["selection"] == sel) & p["outcome"].notna()]
        if len(s):
            y = s["outcome"].astype(float)
            res[f"{market}_{sel}_vs_book_line"] = {
                "n": int(len(s)),
                "brier": metrics.brier(s["probability"], y),
                "hit_rate_when_model_over_55pct": float(y[s["probability"] > 0.55].mean())
                if (s["probability"] > 0.55).any()
                else None,
            }
    return res


def simulate_season(n_teams: int = 20, seasons: int = 3, seed: int = 0) -> pd.DataFrame:
    """Synthetic league with known strengths; used by tests."""
    rng = np.random.default_rng(seed)
    off, dfn = rng.normal(0, 4, n_teams), rng.normal(0, 4, n_teams)
    rows = []
    t0 = pd.Timestamp("2019-10-20 00:00", tz="UTC")
    for s in range(seasons):
        start = t0 + pd.Timedelta(days=365 * s)
        for d in range(160):
            day = start + pd.Timedelta(days=d)
            order = rng.permutation(n_teams)
            for h, a in zip(order[: n_teams // 2 : 2], order[1 : n_teams // 2 : 2]):
                hp = rng.normal(110 + 3 + off[h] - dfn[a], 9)
                ap = rng.normal(110 + off[a] - dfn[h], 9)
                if round(hp) == round(ap):
                    hp += 1
                rows.append(
                    {
                        "date": day.strftime("%Y-%m-%d"),
                        "home_team": f"T{h}",
                        "away_team": f"T{a}",
                        "home_points": round(hp),
                        "away_points": round(ap),
                        "spread_line": -round((3 + off[h] - dfn[a] - off[a] + dfn[h]) * 2) / 2 + 0.5,
                        "total_line": 220.5,
                    }
                )
    return pd.DataFrame(rows)
