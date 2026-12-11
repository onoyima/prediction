"""Dixon-Coles (1997) bivariate Poisson model with time-decay weighting.

log(lambda_home) = attack[home] - defence[away] + home_advantage
log(lambda_away) = attack[away] - defence[home]

The low-score dependence correction ``tau`` (parameter ``rho``) adjusts the
probabilities of 0-0, 1-0, 0-1 and 1-1. Matches are weighted by
``exp(-xi * days_before_reference)`` so recent form counts more.

Attack ratings are centred (mean zero) for identifiability, and a small
ridge penalty keeps ratings of rarely-seen teams close to average.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

DEFAULT_XI = 0.0019  # per day; ~1 year half-life (ln2/365), close to Dixon & Coles' choice


def _tau(x, y, lam, mu, rho):
    t = np.ones_like(lam)
    t = np.where((x == 0) & (y == 0), 1 - lam * mu * rho, t)
    t = np.where((x == 0) & (y == 1), 1 + lam * rho, t)
    t = np.where((x == 1) & (y == 0), 1 + mu * rho, t)
    t = np.where((x == 1) & (y == 1), 1 - rho, t)
    return t


@dataclass
class DixonColes:
    xi: float = DEFAULT_XI
    ridge: float = 1e-3
    max_goals: int = 10
    teams_: list[str] = field(default_factory=list)
    attack_: np.ndarray | None = None
    defence_: np.ndarray | None = None
    home_adv_: float = 0.0
    rho_: float = 0.0
    n_matches_: dict[str, int] = field(default_factory=dict)
    fitted_at_: pd.Timestamp | None = None

    # ------------------------------------------------------------------ fitting
    def fit(self, matches: pd.DataFrame, reference_time=None) -> DixonColes:
        """Fit on a frame with home_team, away_team, fthg, ftag, kickoff_at."""
        if matches.empty:
            raise ValueError("no training matches")
        ref = pd.Timestamp(reference_time) if reference_time is not None else matches["kickoff_at"].max()
        if ref.tzinfo is None:
            ref = ref.tz_localize("UTC")
        self.fitted_at_ = ref
        teams = sorted(set(matches["home_team"]) | set(matches["away_team"]))
        idx = {t: i for i, t in enumerate(teams)}
        n = len(teams)
        h = matches["home_team"].map(idx).to_numpy()
        a = matches["away_team"].map(idx).to_numpy()
        x = matches["fthg"].to_numpy(dtype=float)
        y = matches["ftag"].to_numpy(dtype=float)
        days = (ref - matches["kickoff_at"]).dt.total_seconds().to_numpy() / 86400.0
        w = np.exp(-self.xi * np.clip(days, 0, None))
        w = w / w.mean()
        is00, is01, is10, is11 = (x == 0) & (y == 0), (x == 0) & (y == 1), (x == 1) & (y == 0), (x == 1) & (y == 1)

        def unpack(theta):
            att = theta[:n] - theta[:n].mean()
            return att, theta[n : 2 * n], theta[2 * n], theta[2 * n + 1]

        def nll_grad(theta):
            att, dfc, home, rho = unpack(theta)
            log_lam = att[h] - dfc[a] + home
            log_mu = att[a] - dfc[h]
            lam, mu = np.exp(log_lam), np.exp(log_mu)
            tau = np.clip(_tau(x, y, lam, mu, rho), 1e-10, None)
            ll = w * (np.log(tau) + x * log_lam - lam + y * log_mu - mu)
            # derivatives of log tau
            dlt_dloglam = np.where(is00, -lam * mu * rho, np.where(is01, lam * rho, 0.0)) / tau
            dlt_dlogmu = np.where(is00, -lam * mu * rho, np.where(is10, mu * rho, 0.0)) / tau
            dlt_drho = (
                np.where(is00, -lam * mu, np.where(is01, lam, np.where(is10, mu, np.where(is11, -1.0, 0.0)))) / tau
            )
            g_lam = w * (x - lam + dlt_dloglam)
            g_mu = w * (y - mu + dlt_dlogmu)
            g_att = np.bincount(h, g_lam, n) + np.bincount(a, g_mu, n)
            g_att = g_att - g_att.mean()
            g_def = -np.bincount(a, g_lam, n) - np.bincount(h, g_mu, n)
            g_home = g_lam.sum()
            g_rho = (w * dlt_drho).sum()
            pen = self.ridge * (np.sum(att**2) + np.sum(dfc**2))
            grad = -np.concatenate([g_att, g_def, [g_home, g_rho]])
            grad[:n] += 2 * self.ridge * att  # att is already mean-centred, so this is the exact gradient
            grad[n : 2 * n] += 2 * self.ridge * dfc
            return -ll.sum() + pen, grad

        theta0 = np.zeros(2 * n + 2)
        theta0[2 * n] = 0.25
        bounds = [(None, None)] * (2 * n) + [(-1.0, 1.0), (-0.25, 0.25)]
        res = minimize(nll_grad, theta0, jac=True, method="L-BFGS-B", bounds=bounds)
        if not res.success and "ABNORMAL" not in str(res.message):
            raise RuntimeError(f"Dixon-Coles fit failed: {res.message}")
        att, dfc, home, rho = unpack(res.x)
        self.teams_, self.attack_, self.defence_ = teams, att, dfc
        self.home_adv_, self.rho_ = float(home), float(rho)
        counts = pd.concat([matches["home_team"], matches["away_team"]]).value_counts()
        self.n_matches_ = counts.to_dict()
        return self

    # --------------------------------------------------------------- prediction
    def knows(self, team: str) -> bool:
        return team in self.n_matches_

    def expected_goals(self, home: str, away: str) -> tuple[float, float]:
        idx = {t: i for i, t in enumerate(self.teams_)}
        if home not in idx or away not in idx:
            raise KeyError(f"unknown team: {home if home not in idx else away}")
        hi, ai = idx[home], idx[away]
        lam = np.exp(self.attack_[hi] - self.defence_[ai] + self.home_adv_)
        mu = np.exp(self.attack_[ai] - self.defence_[hi])
        return float(lam), float(mu)

    def score_matrix(self, home: str, away: str) -> np.ndarray:
        lam, mu = self.expected_goals(home, away)
        g = np.arange(self.max_goals + 1)
        m = np.outer(poisson.pmf(g, lam), poisson.pmf(g, mu))
        m[0, 0] *= 1 - lam * mu * self.rho_
        m[0, 1] *= 1 + lam * self.rho_
        m[1, 0] *= 1 + mu * self.rho_
        m[1, 1] *= 1 - self.rho_
        return m / m.sum()

    def params(self) -> dict:
        return {
            "xi": self.xi,
            "ridge": self.ridge,
            "home_advantage": self.home_adv_,
            "rho": self.rho_,
            "ratings": {
                t: {"attack": float(a), "defence": float(d)}
                for t, a, d in zip(self.teams_, self.attack_, self.defence_)
            },
        }
