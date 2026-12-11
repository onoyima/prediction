import numpy as np
from models.football.dixon_coles import DixonColes
from models.football.markets import market_probabilities, settle
from scipy.optimize import approx_fprime

from .conftest import simulate_league


def test_recovers_known_parameters():
    df, truth = simulate_league(n_teams=12, seasons=6, home_adv=0.3, seed=1)
    model = DixonColes(xi=0.0).fit(df)
    assert abs(model.home_adv_ - 0.3) < 0.08
    est = dict(zip(model.teams_, model.attack_))
    true_att = dict(zip(truth["teams"], truth["attack"]))
    corr = np.corrcoef([est[t] for t in truth["teams"]], [true_att[t] for t in truth["teams"]])[0, 1]
    assert corr > 0.9


def test_score_matrix_and_markets_consistent():
    df, _ = simulate_league(seed=2)
    model = DixonColes().fit(df)
    m = model.score_matrix("Team00", "Team01")
    assert np.isclose(m.sum(), 1.0) and (m >= 0).all()
    probs = {(r["market"], r["selection"], r["line"]): r["probability"] for r in market_probabilities(m)}
    assert np.isclose(probs[("1x2", "home", None)] + probs[("1x2", "draw", None)] + probs[("1x2", "away", None)], 1)
    assert np.isclose(probs[("ou", "over", 2.5)] + probs[("ou", "under", 2.5)], 1)
    assert np.isclose(probs[("dc", "1x", None)], probs[("1x2", "home", None)] + probs[("1x2", "draw", None)])
    assert probs[("ou", "over", 0.5)] > probs[("ou", "over", 1.5)] > probs[("ou", "over", 2.5)]


def test_analytic_gradient_matches_numeric():
    """Fit exposes the objective via a tiny re-implementation check: compare at the optimum's neighbourhood."""
    df, _ = simulate_league(n_teams=6, seasons=1, seed=3)
    model = DixonColes(xi=0.0, ridge=0.01)
    captured = {}
    import scipy.optimize as so

    real_minimize = so.minimize

    def spy(fun, x0, **kw):
        captured["fun"] = fun
        return real_minimize(fun, x0, **kw)

    import models.football.dixon_coles as dc

    dc.minimize, orig = spy, dc.minimize
    try:
        model.fit(df)
    finally:
        dc.minimize = orig
    rng = np.random.default_rng(0)
    theta = rng.normal(0, 0.2, 2 * 6 + 2)
    theta[-1] = 0.05
    analytic = captured["fun"](theta)[1]
    numeric = approx_fprime(theta, lambda t: captured["fun"](t)[0], 1e-6)
    # attack params are only identified up to a constant; compare centred
    analytic[:6] -= analytic[:6].mean()
    numeric[:6] -= numeric[:6].mean()
    assert np.allclose(analytic, numeric, atol=1e-3, rtol=1e-3)


def test_settle():
    assert settle("1x2", "home", None, 2, 1)
    assert settle("dc", "x2", None, 1, 1)
    assert settle("ou", "under", 2.5, 1, 1) and not settle("ou", "over", 2.5, 1, 1)
    assert settle("btts", "no", None, 0, 3)
    assert settle("away_goals", "over", 1.5, 0, 2)


def test_unknown_team_raises():
    df, _ = simulate_league(seed=4)
    model = DixonColes().fit(df)
    assert not model.knows("Promoted FC")
    try:
        model.score_matrix("Promoted FC", "Team00")
    except KeyError:
        pass
    else:
        raise AssertionError("expected KeyError")
