import numpy as np
import pytest
from app.odds.margin import closing_line_value, devig_power, devig_proportional, devig_shin, expected_value, overround

ODDS = [1.80, 3.60, 4.50]


@pytest.mark.parametrize("fn", [devig_proportional, devig_power, devig_shin])
def test_devig_sums_to_one(fn):
    p = fn(ODDS)
    assert np.isclose(p.sum(), 1.0)
    assert (p > 0).all()
    assert p[0] > p[1] > p[2]


def test_power_and_shin_shift_margin_onto_longshot():
    prop, power = devig_proportional(ODDS), devig_power(ODDS)
    assert power[0] > prop[0] and power[2] < prop[2]


def test_blueprint_ev_example():
    assert np.isclose(expected_value(0.60, 2.20), 0.32)
    assert overround(ODDS) > 1
    assert np.isclose(closing_line_value(2.2, 2.0), 0.1)
