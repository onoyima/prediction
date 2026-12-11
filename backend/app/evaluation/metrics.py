"""Probability-quality metrics: Brier, log loss, calibration (ECE, reliability), hit-rate CIs."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

EPS = 1e-12


def brier(p, y) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


def log_loss(p, y) -> float:
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def multiclass_brier(P, outcome_idx) -> float:
    """Brier for K-outcome forecasts (e.g. 1X2). P: (n, K), outcome_idx: (n,)."""
    P = np.asarray(P, float)
    Y = np.zeros_like(P)
    Y[np.arange(len(P)), np.asarray(outcome_idx)] = 1
    return float(np.mean(np.sum((P - Y) ** 2, axis=1)))


def multiclass_log_loss(P, outcome_idx) -> float:
    P = np.clip(np.asarray(P, float), EPS, 1)
    return float(-np.mean(np.log(P[np.arange(len(P)), np.asarray(outcome_idx)])))


def wilson_interval(hits: int, n: int, level: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    z = norm.ppf(0.5 + level / 2)
    phat = hits / n
    denom = 1 + z**2 / n
    centre = (phat + z**2 / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / denom
    return (float(centre - half), float(centre + half))


def reliability_table(p, y, bins=10) -> pd.DataFrame:
    """Per probability bin: count, mean forecast, observed frequency, Wilson 95% CI."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1) if isinstance(bins, int) else np.asarray(bins, float)
    which = np.clip(np.digitize(p, edges[1:-1], right=False), 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        mask = which == b
        n = int(mask.sum())
        if n == 0:
            continue
        hits = int(y[mask].sum())
        lo, hi = wilson_interval(hits, n)
        rows.append(
            {
                "bin": f"[{edges[b]:.2f}, {edges[b + 1]:.2f})",
                "n": n,
                "mean_predicted": float(p[mask].mean()),
                "observed": hits / n,
                "ci_low": lo,
                "ci_high": hi,
            }
        )
    return pd.DataFrame(rows)


def expected_calibration_error(p, y, bins: int = 10) -> float:
    t = reliability_table(p, y, bins)
    if t.empty:
        return float("nan")
    return float(np.sum(t["n"] * (t["mean_predicted"] - t["observed"]).abs()) / t["n"].sum())
