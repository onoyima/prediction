"""Walk-forward (chronological) backtesting.

For each step (default: 7 days) starting at time ``t``:
  1. take only matches whose result was public before ``t`` (``results_known_at``),
     inside a rolling training window;
  2. fit a fresh model, as of ``t``;
  3. predict every match kicking off in ``[t, t + step)``.

No information from on or after ``t`` reaches the model. Odds are *not* model
inputs; they are used afterwards for the market benchmark (closing prices) and
the selection / paper-betting layer (pre-match prices).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from models.football.dixon_coles import DixonColes
from models.football.markets import market_probabilities, settle

from app.evaluation import metrics
from app.features.asof import assert_no_leakage, results_known_at
from app.odds.margin import devig_power, expected_value
from app.predictions.selection import TIERS, SelectionRules, decide


@dataclass
class BacktestConfig:
    window_days: int = 3 * 365
    step_days: int = 7
    min_training_matches: int = 200
    rules: SelectionRules = field(default_factory=SelectionRules)
    decision_book: tuple[str, str] = ("market_avg", "pre_match")
    benchmark_books: tuple[tuple[str, str], ...] = (
        ("pinnacle", "closing"),
        ("market_avg", "closing"),
        ("pinnacle", "pre_match"),
        ("market_avg", "pre_match"),
    )


def market_probabilities_from_odds(odds: pd.DataFrame, bookmaker: str, snapshot: str) -> pd.DataFrame:
    """De-vigged (power method) 1X2 and O/U 2.5 probabilities for one book; long format."""
    sub = odds[(odds["bookmaker"] == bookmaker) & (odds["snapshot_type"] == snapshot)]
    rows = []
    for (mid, market, line), g in sub.groupby(["match_id", "market", sub["line"].fillna(-1)]):
        if market == "1x2" and len(g) == 3:
            pass
        elif market == "ou" and line == 2.5 and len(g) == 2:
            pass
        else:
            continue
        probs = devig_power(g["decimal_odds"].to_numpy())
        for sel, p, o in zip(g["selection"], probs, g["decimal_odds"]):
            rows.append(
                {
                    "match_id": mid,
                    "market": market,
                    "selection": sel,
                    "line": None if line == -1 else line,
                    "market_probability": p,
                    "odds": o,
                }
            )
    return pd.DataFrame(rows, columns=["match_id", "market", "selection", "line", "market_probability", "odds"])


def walk_forward(
    matches: pd.DataFrame,
    start,
    end=None,
    *,
    config: BacktestConfig | None = None,
    model_factory: Callable[[], DixonColes] = DixonColes,
    progress: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Return one row per (match, market, selection) predicted out-of-sample."""
    cfg = config or BacktestConfig()
    matches = matches.sort_values("kickoff_at").reset_index(drop=True)
    t = pd.Timestamp(start, tz="UTC") if pd.Timestamp(start).tzinfo is None else pd.Timestamp(start)
    end = matches["kickoff_at"].max() + pd.Timedelta(seconds=1) if end is None else pd.Timestamp(end, tz="UTC")
    step = pd.Timedelta(days=cfg.step_days)
    out = []
    while t < end:
        block = matches[(matches["kickoff_at"] >= t) & (matches["kickoff_at"] < t + step)]
        if not block.empty:
            train = results_known_at(matches, t)
            train = train[train["kickoff_at"] >= t - pd.Timedelta(days=cfg.window_days)]
            assert_no_leakage(train, t)
            if len(train) >= cfg.min_training_matches:
                model = model_factory().fit(train, reference_time=t)
                for r in block.itertuples(index=False):
                    if not (model.knows(r.home_team) and model.knows(r.away_team)):
                        out.append(
                            {
                                "match_id": r.match_id,
                                "kickoff_at": r.kickoff_at,
                                "as_of": t,
                                "home_team": r.home_team,
                                "away_team": r.away_team,
                                "market": "1x2",
                                "selection": None,
                                "line": None,
                                "probability": np.nan,
                                "outcome": None,
                                "n_home": model.n_matches_.get(r.home_team, 0),
                                "n_away": model.n_matches_.get(r.away_team, 0),
                                "unpredictable": True,
                            }
                        )
                        continue
                    mat = model.score_matrix(r.home_team, r.away_team)
                    for mp in market_probabilities(mat):
                        out.append(
                            {
                                "match_id": r.match_id,
                                "kickoff_at": r.kickoff_at,
                                "as_of": t,
                                "home_team": r.home_team,
                                "away_team": r.away_team,
                                **mp,
                                "outcome": settle(mp["market"], mp["selection"], mp["line"], r.fthg, r.ftag),
                                "n_home": model.n_matches_[r.home_team],
                                "n_away": model.n_matches_[r.away_team],
                                "unpredictable": False,
                            }
                        )
                if progress:
                    progress(f"{t.date()} train={len(train)} predicted={len(block)}")
        t += step
    return pd.DataFrame(out)


def attach_market(preds: pd.DataFrame, odds: pd.DataFrame | None, cfg: BacktestConfig | None = None) -> pd.DataFrame:
    """Add benchmark (closing) and decision (pre-match) market probabilities, then apply selection rules."""
    cfg = cfg or BacktestConfig()
    p = preds[~preds["unpredictable"]].copy()
    p["line_key"] = p["line"].fillna(-1)
    if odds is not None and not odds.empty:
        bench = None
        for bk, snap in cfg.benchmark_books:
            mp = market_probabilities_from_odds(odds, bk, snap)
            if mp.empty:
                continue
            mp = mp.rename(columns={"market_probability": "benchmark_probability"}).drop(columns="odds")
            mp["benchmark_source"] = f"{bk}/{snap}"
            bench = (
                mp
                if bench is None
                else pd.concat(
                    [
                        bench,
                        mp[
                            ~mp.set_index(["match_id", "market", "selection"]).index.isin(
                                bench.set_index(["match_id", "market", "selection"]).index
                            )
                        ],
                    ]
                )
            )
        dec = market_probabilities_from_odds(odds, *cfg.decision_book).rename(
            columns={"market_probability": "decision_market_probability", "odds": "decision_odds"}
        )
        for extra in (bench, dec):
            if extra is not None and not extra.empty:
                extra = extra.assign(line_key=extra["line"].fillna(-1)).drop(columns="line")
                p = p.merge(extra, on=["match_id", "market", "selection", "line_key"], how="left")
    for col in ("benchmark_probability", "decision_market_probability", "decision_odds", "benchmark_source"):
        if col not in p:
            p[col] = np.nan
    decisions = [
        decide(pr, nh, na, None if pd.isna(mp) else mp, cfg.rules)
        for pr, nh, na, mp in zip(p["probability"], p["n_home"], p["n_away"], p["decision_market_probability"])
    ]
    p["decision"] = [d[0] for d in decisions]
    p["tier"] = [d[1] for d in decisions]
    p["reasons"] = [",".join(d[2]) for d in decisions]
    p["ev"] = [
        expected_value(pr, o) if not pd.isna(o) else np.nan for pr, o in zip(p["probability"], p["decision_odds"])
    ]
    return p.drop(columns="line_key")


# ------------------------------------------------------------------------------ reports


def summary(p: pd.DataFrame, preds_all: pd.DataFrame | None = None) -> dict:
    """Headline metrics. Model vs market are compared only on matches where both exist."""
    res: dict = {}
    if preds_all is not None:
        n_matches = preds_all["match_id"].nunique()
        n_unpred = preds_all.loc[preds_all["unpredictable"], "match_id"].nunique()
        res["matches"] = int(n_matches)
        res["matches_not_predictable"] = int(n_unpred)
    order = ["home", "draw", "away"]
    x = p[p["market"] == "1x2"]
    P = x.pivot_table(index="match_id", columns="selection", values="probability")[order]
    Y = x.pivot_table(index="match_id", columns="selection", values="outcome", aggfunc="first")[order].astype(float)
    y_idx = Y.to_numpy().argmax(axis=1)
    res["1x2_model"] = {
        "n": len(P),
        "brier": metrics.multiclass_brier(P.to_numpy(), y_idx),
        "log_loss": metrics.multiclass_log_loss(P.to_numpy(), y_idx),
        "accuracy_top_pick": float((P.to_numpy().argmax(axis=1) == y_idx).mean()),
    }
    B = x.pivot_table(index="match_id", columns="selection", values="benchmark_probability")
    if not B.empty and set(order) <= set(B.columns):
        B = B[order].dropna()
        common = B.index
        Pm, Ym = P.loc[common].to_numpy(), Y.loc[common].to_numpy().argmax(axis=1)
        res["1x2_head_to_head"] = {
            "n": len(common),
            "model_brier": metrics.multiclass_brier(Pm, Ym),
            "market_brier": metrics.multiclass_brier(B.to_numpy(), Ym),
            "model_log_loss": metrics.multiclass_log_loss(Pm, Ym),
            "market_log_loss": metrics.multiclass_log_loss(B.to_numpy(), Ym),
        }
    for market, sel, line in (("ou", "over", 2.5), ("btts", "yes", None)):
        s = p[(p["market"] == market) & (p["selection"] == sel)]
        if line is not None:
            s = s[s["line"] == line]
        if s.empty:
            continue
        key = f"{market}_{sel}{'' if line is None else '_' + str(line)}"
        res[key] = {
            "n": len(s),
            "brier": metrics.brier(s["probability"], s["outcome"].astype(float)),
            "log_loss": metrics.log_loss(s["probability"], s["outcome"].astype(float)),
            "ece": metrics.expected_calibration_error(s["probability"], s["outcome"].astype(float)),
        }
    all_bin = p.dropna(subset=["probability"])
    res["calibration_all_markets_ece"] = metrics.expected_calibration_error(
        all_bin["probability"], all_bin["outcome"].astype(float), 20
    )
    return res


def tier_report(p: pd.DataFrame, only_selected: bool = True, markets: list[str] | None = None) -> pd.DataFrame:
    """Observed hit rate per tier with Wilson 95% CI. The honest test of the tier targets."""
    df = p if not only_selected else p[p["decision"] == "selected"]
    if markets:
        df = df[df["market"].isin(markets)]
    rows = []
    for name, lo, hi in TIERS:
        s = df[(df["probability"] >= lo) & (df["probability"] < hi)]
        n, hits = len(s), int(s["outcome"].astype(bool).sum())
        ci = metrics.wilson_interval(hits, n)
        rows.append(
            {
                "tier": name,
                "band": f"{lo:.0%}-{hi:.0%}",
                "n": n,
                "mean_predicted": float(s["probability"].mean()) if n else np.nan,
                "observed_hit_rate": hits / n if n else np.nan,
                "ci_low": ci[0],
                "ci_high": ci[1],
                "matches": int(s["match_id"].nunique()),
            }
        )
    return pd.DataFrame(rows)


def paper_betting(p: pd.DataFrame, min_ev: float = 0.03, stake: float = 1.0) -> dict:
    """Flat-stake simulation on selected predictions with decision-book odds and EV >= min_ev.

    Also reports closing-line value (CLV): the bet's expected value judged by the
    margin-free closing price. Positive average CLV is the earliest reliable sign of
    a genuine edge; profit over a few hundred bets is mostly noise.
    """
    bets = p[(p["decision"] == "selected") & p["decision_odds"].notna() & (p["ev"] >= min_ev)]
    if bets.empty:
        return {"bets": 0}
    pnl = np.where(bets["outcome"].astype(bool), stake * (bets["decision_odds"] - 1), -stake)
    curve = np.cumsum(pnl)
    drawdown = float(np.max(np.maximum.accumulate(np.concatenate([[0], curve]))[1:] - curve))
    res = {
        "bets": int(len(bets)),
        "hit_rate": float(bets["outcome"].astype(bool).mean()),
        "mean_odds": float(bets["decision_odds"].mean()),
        "profit_units": float(pnl.sum()),
        "roi": float(pnl.sum() / (stake * len(bets))),
        "max_drawdown_units": drawdown,
    }
    closing = bets["benchmark_source"].astype(str).str.endswith("/closing") & bets["benchmark_probability"].notna()
    if closing.any():
        clv = bets.loc[closing, "decision_odds"] * bets.loc[closing, "benchmark_probability"] - 1
        res["clv_bets"] = int(closing.sum())
        res["mean_clv"] = float(clv.mean())
        res["share_beating_close"] = float((clv > 0).mean())
    by_market = {}
    for key, g in bets.assign(pnl=pnl).groupby(bets["market"] + ":" + bets["selection"]):
        by_market[key] = {"bets": int(len(g)), "roi": float(g["pnl"].sum() / (stake * len(g)))}
    res["by_market"] = by_market
    return res


def tier_report_by_market(p: pd.DataFrame, tier: str = "A", only_selected: bool = True) -> pd.DataFrame:
    """Which markets make up a tier, and how each performed. High tiers are usually low-odds markets."""
    lo, hi = next((lo, hi) for name, lo, hi in TIERS if name == tier)
    df = p if not only_selected else p[p["decision"] == "selected"]
    s = df[(df["probability"] >= lo) & (df["probability"] < hi)].copy()
    if s.empty:
        return pd.DataFrame()
    s["key"] = s["market"] + ":" + s["selection"] + s["line"].map(lambda v: "" if pd.isna(v) else f"@{v}")
    rows = []
    for key, g in s.groupby("key"):
        n, hits = len(g), int(g["outcome"].astype(bool).sum())
        lo_ci, hi_ci = metrics.wilson_interval(hits, n)
        rows.append(
            {
                "market": key,
                "n": n,
                "mean_predicted": g["probability"].mean(),
                "observed_hit_rate": hits / n,
                "ci_low": lo_ci,
                "ci_high": hi_ci,
                "fair_odds": 1 / g["probability"].mean(),
            }
        )
    return pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)


def apply_calibration(preds: pd.DataFrame, min_samples: int = 500) -> pd.DataFrame:
    """Replace ``probability`` with walk-forward isotonic estimates (raw kept in ``probability_raw``).

    1X2 probabilities are re-normalised per match so they still sum to one.
    """
    from app.evaluation.calibration import walk_forward_isotonic

    out = preds.copy()
    ok = ~out["unpredictable"]
    out["probability_raw"] = out["probability"]
    out.loc[ok, "probability"] = walk_forward_isotonic(out[ok], min_samples=min_samples)
    m = ok & (out["market"] == "1x2")
    out.loc[m, "probability"] = out.loc[m, "probability"] / out.loc[m].groupby("match_id")["probability"].transform(
        "sum"
    )
    return out
