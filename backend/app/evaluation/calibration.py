"""Walk-forward probability calibration (isotonic regression).

For a prediction made as of time ``t``, the calibrator is fitted only on
earlier out-of-sample predictions whose outcome was known before ``t``.
One calibrator per (market, selection, line); falls back to the raw
probability until ``min_samples`` earlier predictions exist.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

RESULT_DELAY = pd.Timedelta(days=1)  # conservative: outcome usable one day after kick-off


def walk_forward_isotonic(p: pd.DataFrame, min_samples: int = 500) -> pd.Series:
    """Return calibrated probabilities aligned with ``p.index``."""
    out = pd.Series(np.nan, index=p.index, dtype=float)
    keys = ["market", "selection", p["line"].fillna(-1).rename("line_key")]
    for _, g in p.groupby(keys, sort=False):
        g = g.sort_values("as_of")
        known_at = g["kickoff_at"] + RESULT_DELAY
        for as_of, block in g.groupby("as_of", sort=True):
            hist = g[known_at <= as_of]
            if len(hist) < min_samples:
                out.loc[block.index] = block["probability"]
                continue
            iso = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip")
            iso.fit(hist["probability"], hist["outcome"].astype(float))
            out.loc[block.index] = iso.predict(block["probability"])
    return out
