"""Bookmaker odds helpers: implied probability, margin removal, expected value."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


def implied(odds) -> np.ndarray:
    return 1.0 / np.asarray(odds, dtype=float)


def overround(odds) -> float:
    return float(implied(odds).sum())


def devig_proportional(odds) -> np.ndarray:
    """Scale implied probabilities to sum to 1 (simplest; over-weights longshots)."""
    p = implied(odds)
    return p / p.sum()


def devig_power(odds) -> np.ndarray:
    """Find k with sum(p_i ** k) = 1. Handles favourite-longshot bias better than proportional."""
    p = implied(odds)
    if abs(p.sum() - 1) < 1e-12:
        return p
    k = brentq(lambda k: (p**k).sum() - 1.0, 0.01, 100.0)
    return p**k


def devig_shin(odds) -> np.ndarray:
    """Shin (1993) model: margin attributed to insider trading."""
    p = implied(odds)
    s = p.sum()
    if abs(s - 1) < 1e-12:
        return p

    def probs(z: float) -> np.ndarray:
        return (np.sqrt(z**2 + 4 * (1 - z) * p**2 / s) - z) / (2 * (1 - z))

    z = brentq(lambda z: probs(z).sum() - 1.0, 0.0, 0.999)
    return probs(z)


def expected_value(probability: float, decimal_odds: float) -> float:
    """EV per unit stake: p * odds - 1. An estimate, never a guaranteed return."""
    return probability * decimal_odds - 1.0


def closing_line_value(taken_odds: float, closing_odds: float) -> float:
    """Positive when the price taken beat the closing price."""
    return taken_odds / closing_odds - 1.0
