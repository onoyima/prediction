import numpy as np
import pandas as pd
from app.evaluation.tennis_backtest import predict_markets, simulate_tour, summary
from app.processors.tennis_sackmann import parse_matches, parse_score
from models.tennis.elo import TennisElo, run_sequential
from models.tennis.sets import match_prob_from_set, set_markets, set_prob_from_match, set_score_distribution


def test_parse_score():
    assert parse_score("7-6(2) 6-4 6-7(6) 6-3")[:4] == (3, 1, 45, True)
    assert parse_score("6-4 2-1 RET")[3] is False
    assert parse_score("W/O")[3] is False


def test_parse_sackmann(tmp_path):
    from pathlib import Path

    df = pd.read_csv(Path(__file__).parent / "fixtures" / "atp_sample.csv")
    m = parse_matches(df, "atp")
    assert len(m) == 5
    final = m[m["round"] == "F"].iloc[0]
    # p1 is the lower id (Tsitsipas 100644), who lost the final 0-3
    assert final["p1_name"] == "Stefanos Tsitsipas" and not final["p1_won"]
    assert (final["p1_sets"], final["p2_sets"]) == (0, 3)
    assert final["p1_first_set"] is False or final["p1_first_set"] == False  # noqa: E712
    assert final["start_at"] > m[m["round"] == "SF"]["start_at"].max()
    assert not m.loc[m["score"] == "W/O", "completed"].iloc[0]
    # ordering is chronological
    assert m["start_at"].is_monotonic_increasing


def test_set_maths_round_trip():
    for bo in (3, 5):
        for p in (0.2, 0.5, 0.73, 0.95):
            s = set_prob_from_match(p, bo)
            assert np.isclose(match_prob_from_set(s, bo), p)
            d = set_score_distribution(p, bo)
            assert np.isclose(sum(d.values()), 1)
            wins = sum(v for k, v in d.items() if int(k[0]) > int(k[2]))
            assert np.isclose(wins, p)
    mk = {(x["market"], x["selection"]): x["probability"] for x in set_markets(0.7, 3)}
    assert np.isclose(mk[("total_sets", "over")] + mk[("total_sets", "under")], 1)


def test_elo_predicts_before_updating():
    m = simulate_tour(n_players=20, years=1, seed=1)
    seq = run_sequential(m)
    first = seq.iloc[0]
    assert first["p1_prob"] == 0.5 and first["p1_n"] == 0


def test_elo_learns_on_synthetic_tour():
    m = simulate_tour(n_players=60, years=4, seed=2)
    p = predict_markets(m, m["start_at"].quantile(0.5), TennisElo())
    s = summary(p)
    assert s["match_winner"]["accuracy"] > 0.62
    assert s["match_winner"]["ece"] < 0.06
    assert s["match_winner"]["brier"] < 0.24
