import numpy as np
import pandas as pd
from app.evaluation import metrics
from app.evaluation.basketball_backtest import simulate_season, walk_forward
from app.predictions.engine import explain, select
from app.predictions.selection import SelectionRules
from app.processors.basketball_games import parse_games
from models.ensemble.stacking import stack


def _preds():
    g = parse_games(simulate_season(seasons=3, seed=3))
    p = walk_forward(g, g["tipoff_at"].quantile(0.3))
    return p[p["market"] == "h2h"]


def test_stack_is_coherent_and_not_worse_than_models():
    p = _preds()
    w = stack(p, min_samples=300)
    assert w["ensemble"].between(0, 1).all()
    sums = w.groupby("match_id")["ensemble"].sum()
    assert np.allclose(sums, 1)
    h = w[w["selection"] == "home"]
    y = h["outcome"].astype(float)
    b_ens = metrics.brier(h["ensemble"], y)
    worst = max(metrics.brier(h["elo"], y), metrics.brier(h["points"], y))
    assert b_ens <= worst + 1e-3
    assert (w["disagreement"] >= 0).all()
    assert any(isinstance(x, dict) and "elo" in x for x in w["weights"])


def test_selection_rules_and_explanations():
    c = pd.DataFrame(
        [
            {
                "market": "h2h",
                "selection": "home",
                "ensemble": 0.93,
                "n_home": 40,
                "n_away": 40,
                "disagreement": 0.02,
                "odds": 1.12,
            },
            {
                "market": "h2h",
                "selection": "home",
                "ensemble": 0.93,
                "n_home": 40,
                "n_away": 40,
                "disagreement": 0.25,
                "odds": 1.12,
            },
            {
                "market": "h2h",
                "selection": "home",
                "ensemble": 0.80,
                "n_home": 3,
                "n_away": 40,
                "disagreement": 0.01,
                "odds": 1.20,
            },
        ]
    )
    s = select(c)
    assert list(s["decision"]) == ["selected", "rejected", "rejected"]
    assert s["tier"].iloc[0] == "A"
    assert "models_disagree" in s["reasons"].iloc[1]
    assert "insufficient_team_history" in s["reasons"].iloc[2]
    assert explain(s.iloc[0]).startswith("SELECTED")
    assert "models_disagree" in explain(s.iloc[1])
    # with a value requirement, a 93% pick at 1.05 odds (EV < 0) is rejected
    s2 = select(c.assign(odds=1.05), SelectionRules(min_ev=0.02))
    assert "insufficient_value" in s2["reasons"].iloc[0]
