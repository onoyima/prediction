"""Ensemble of independent model forecasts (blueprint section 9).

Not a plain average: for every (market, selection) a logistic regression on the
models' logits is fitted *walk-forward* on earlier settled predictions, so the
weights reflect each model's historical reliability and correlation. Until
enough history exists, it falls back to the mean in logit space.

Also reports model disagreement (max - min probability), which the selection
engine uses to reject or downgrade.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

RESULT_DELAY = pd.Timedelta(days=1)
EPS = 1e-4


def _logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def wide(preds: pd.DataFrame) -> pd.DataFrame:
    """Long (one row per model) -> wide (one column per model)."""
    keys = ["match_id", "kickoff_at", "as_of", "market", "selection", "line_key"]
    p = preds.assign(line_key=preds["line"].fillna(-999.0))
    w = p.pivot_table(index=keys, columns="model", values="probability", aggfunc="first")
    meta = p.groupby(keys)[["outcome", "n_home", "n_away"]].first()
    return w.join(meta).reset_index()


def stack(preds: pd.DataFrame, min_samples: int = 400, C: float = 1.0) -> pd.DataFrame:
    """Return wide frame with per-model columns, ``ensemble``, ``disagreement`` and ``weights``."""
    w = wide(preds)
    models = sorted(preds["model"].unique())
    w = w.dropna(subset=models)
    w["disagreement"] = w[models].max(axis=1) - w[models].min(axis=1)
    w["ensemble"] = np.nan
    w["weights"] = None
    for _, g in w.groupby(["market", "selection", "line_key"], sort=False):
        known_at = g["kickoff_at"] + RESULT_DELAY
        for as_of, block in g.groupby("as_of", sort=True):
            hist = g[(known_at <= as_of) & g["outcome"].notna()]
            Xb = _logit(block[models].to_numpy())
            if len(hist) >= min_samples and hist["outcome"].astype(bool).nunique() == 2:
                lr = LogisticRegression(C=C).fit(_logit(hist[models].to_numpy()), hist["outcome"].astype(int))
                p = lr.predict_proba(Xb)[:, 1]
                wts = dict(zip(models, np.round(lr.coef_[0], 3)), intercept=round(float(lr.intercept_[0]), 3))
            else:
                p = 1 / (1 + np.exp(-Xb.mean(axis=1)))
                wts = {"fallback": "logit_mean"}
            w.loc[block.index, "ensemble"] = p
            w.loc[block.index, "weights"] = [wts] * len(block)
    # keep mutually exclusive outcomes coherent (e.g. home/away) by renormalising per match & market
    excl = w["market"].isin(["h2h", "1x2", "match_winner"])
    w.loc[excl, "ensemble"] = w.loc[excl, "ensemble"] / w.loc[excl].groupby(["match_id", "market"])[
        "ensemble"
    ].transform("sum")
    return w
