import numpy as np
from app.evaluation.basketball_backtest import simulate_season, summary, walk_forward
from app.processors.basketball_games import parse_games
from models.basketball.ratings import PointsRatings, settle


def test_parse_and_markets():
    g = parse_games(simulate_season(seasons=1, seed=1))
    assert g["tipoff_at"].is_monotonic_increasing
    assert (g["result_available_at"] > g["tipoff_at"]).all()
    m = PointsRatings().fit(g)
    mk, exp = m.markets(g.home_team[0], g.away_team[0], -4.5, 220.5)
    p = {(x["market"], x["selection"]): x["probability"] for x in mk}
    assert np.isclose(p[("h2h", "home")] + p[("h2h", "away")], 1)
    assert np.isclose(p[("spread", "home")] + p[("spread", "away")], 1)
    assert 1 < m.home_adv_ < 5


def test_settle_push():
    assert settle("spread", "home", -5, 105, 100) is None
    assert settle("spread", "away", 5.5, 100, 105) is True
    assert settle("total", "over", 200.5, 101, 100) is True


def test_walk_forward_learns_and_has_no_leakage():
    g = parse_games(simulate_season(seasons=3, seed=2))
    p = walk_forward(g, g["tipoff_at"].quantile(0.4))
    assert (p["kickoff_at"] >= p["as_of"]).all()
    s = summary(p)
    assert s["winner_points"]["accuracy"] > 0.6
    assert s["winner_elo"]["accuracy"] > 0.6
    assert s["winner_points"]["ece"] < 0.08
