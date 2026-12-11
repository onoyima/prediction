import numpy as np
import pandas as pd
from app.evaluation import metrics
from app.evaluation.backtest import BacktestConfig, apply_calibration, attach_market, summary, tier_report, walk_forward
from app.features.asof import assert_no_leakage
from models.football.dixon_coles import DixonColes

from .conftest import simulate_league


def test_walk_forward_never_trains_on_the_future():
    df, _ = simulate_league(n_teams=10, seasons=3, seed=5)
    seen = []

    class Spy(DixonColes):
        def fit(self, matches, reference_time=None):
            seen.append((matches["result_available_at"].max(), pd.Timestamp(reference_time)))
            return super().fit(matches, reference_time)

    start = df["kickoff_at"].quantile(0.6)
    cfg = BacktestConfig(min_training_matches=50)
    preds = walk_forward(df, start, config=cfg, model_factory=Spy)
    assert seen, "model was never fitted"
    for max_known, t in seen:
        assert max_known <= t
    assert (preds["kickoff_at"] >= preds["as_of"]).all()
    assert set(preds["match_id"]) == set(df.loc[df["kickoff_at"] >= start, "match_id"])


def test_assert_no_leakage_raises():
    df, _ = simulate_league(seed=6)
    t = df["kickoff_at"].median()
    try:
        assert_no_leakage(df, t)
    except AssertionError:
        pass
    else:
        raise AssertionError("leakage not detected")


def test_end_to_end_reports():
    df, _ = simulate_league(n_teams=10, seasons=4, seed=7)
    cfg = BacktestConfig(min_training_matches=50)
    preds = walk_forward(df, df["kickoff_at"].quantile(0.5), config=cfg)
    cal = apply_calibration(preds, min_samples=100)
    p = attach_market(cal, None, cfg)
    s = summary(p, preds)
    assert s["1x2_model"]["n"] == preds["match_id"].nunique()
    # 1x2 still sums to one after calibration
    sums = p[p.market == "1x2"].groupby("match_id")["probability"].sum()
    assert np.allclose(sums, 1)
    t = tier_report(p, only_selected=False)
    assert list(t["tier"]) == ["A", "B", "C"]


def test_metrics_basics():
    assert metrics.brier([1, 0], [1, 0]) == 0
    assert metrics.log_loss([0.5], [1]) == np.log(2)
    lo, hi = metrics.wilson_interval(95, 100)
    assert lo < 0.95 < hi and hi < 1
    p = np.full(1000, 0.7)
    y = (np.arange(1000) < 700).astype(float)
    assert metrics.expected_calibration_error(p, y) < 1e-9


def test_market_benchmark_and_paper_betting():
    from app.evaluation.backtest import paper_betting

    df, _ = simulate_league(n_teams=10, seasons=3, seed=9)
    cfg = BacktestConfig(min_training_matches=50)
    preds = walk_forward(df, df["kickoff_at"].quantile(0.6), config=cfg)
    rows = []
    for r in preds[(preds.market == "1x2") & ~preds.unpredictable].itertuples():
        for snap in ("pre_match", "closing"):
            rows.append(
                {
                    "match_id": r.match_id,
                    "bookmaker": "market_avg",
                    "market": "1x2",
                    "selection": r.selection,
                    "line": np.nan,
                    "decimal_odds": 1 / (r.probability * 1.05),
                    "snapshot_type": snap,
                    "available_at": r.kickoff_at,
                    "available_at_estimated": True,
                }
            )
    odds = pd.DataFrame(rows)
    p = attach_market(preds, odds, cfg)
    x = p[p.market == "1x2"]
    assert x["benchmark_probability"].notna().all()
    assert (x["benchmark_source"] == "market_avg/closing").all()
    # de-vigged market equals the model here, so no disagreement rejections and EV = 1/1.05 - 1 < 0
    assert not x["reasons"].str.contains("disagreement").any()
    assert paper_betting(p)["bets"] == 0
    s = summary(p, preds)
    # power de-vig of a proportional margin is close to, not exactly, the model
    assert abs(s["1x2_head_to_head"]["model_brier"] - s["1x2_head_to_head"]["market_brier"]) < 0.005
