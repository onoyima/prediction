"""Point-in-time ("as of") views. Every model input must go through these.

The rule: to reproduce a prediction made at time ``t`` you may only use
records whose ``available_at`` (or ``result_available_at``) is <= ``t``.
"""

from __future__ import annotations

import pandas as pd


def to_utc(t) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def results_known_at(matches: pd.DataFrame, t) -> pd.DataFrame:
    """Completed matches whose result was public at time ``t``."""
    return matches[matches["result_available_at"] <= to_utc(t)]


def odds_known_at(odds: pd.DataFrame, t) -> pd.DataFrame:
    return odds[odds["available_at"] <= to_utc(t)]


def assert_no_leakage(train: pd.DataFrame, t) -> None:
    """Raise if any training row's result was not yet known at ``t``."""
    late = train["result_available_at"] > to_utc(t)
    if late.any():
        raise AssertionError(f"{int(late.sum())} training rows were not available at {t}")
