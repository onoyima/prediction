"""Points-based team ratings (offence/defence) fitted by weighted ridge least squares.

home_points = base + home_adv + off[home] - def[away] + e
away_points = base            + off[away] - def[home] + e

Margin and total are then treated as normal variables whose spread is estimated
from the training residuals, giving win, spread and total probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import norm


@dataclass
class PointsRatings:
    half_life_days: float = 90.0
    ridge: float = 5.0
    teams_: list[str] = field(default_factory=list)
    off_: np.ndarray | None = None
    def_: np.ndarray | None = None
    base_: float = 0.0
    home_adv_: float = 0.0
    sd_margin_: float = 12.0
    sd_total_: float = 18.0
    n_games_: dict = field(default_factory=dict)

    def fit(self, games: pd.DataFrame, reference_time=None) -> PointsRatings:
        ref = pd.Timestamp(reference_time) if reference_time is not None else games["tipoff_at"].max()
        teams = sorted(set(games["home_team"]) | set(games["away_team"]))
        idx = {t: i for i, t in enumerate(teams)}
        n, g = len(teams), len(games)
        h = games["home_team"].map(idx).to_numpy()
        a = games["away_team"].map(idx).to_numpy()
        age = (ref - games["tipoff_at"]).dt.total_seconds().to_numpy() / 86400
        w = 0.5 ** (np.clip(age, 0, None) / self.half_life_days)
        # columns: base, home, off[n], def[n]
        X = np.zeros((2 * g, 2 + 2 * n))
        X[:, 0] = 1
        X[:g, 1] = 1
        X[np.arange(g), 2 + h] = 1
        X[np.arange(g), 2 + n + a] = -1
        X[g + np.arange(g), 2 + a] = 1
        X[g + np.arange(g), 2 + n + h] = -1
        y = np.concatenate([games["home_points"].to_numpy(float), games["away_points"].to_numpy(float)])
        ww = np.concatenate([w, w])
        P = np.diag([0.0, 0.0] + [self.ridge] * (2 * n))
        A = X.T @ (X * ww[:, None]) + P
        beta = np.linalg.solve(A, X.T @ (ww * y))
        self.teams_, self.base_, self.home_adv_ = teams, beta[0], beta[1]
        self.off_, self.def_ = beta[2 : 2 + n], beta[2 + n :]
        pred = X @ beta
        ph, pa = pred[:g], pred[g:]
        rm = (games["home_points"] - games["away_points"]).to_numpy() - (ph - pa)
        rt = (games["home_points"] + games["away_points"]).to_numpy() - (ph + pa)
        self.sd_margin_ = float(np.sqrt(np.average(rm**2, weights=w)))
        self.sd_total_ = float(np.sqrt(np.average(rt**2, weights=w)))
        self.n_games_ = pd.concat([games["home_team"], games["away_team"]]).value_counts().to_dict()
        return self

    def knows(self, team: str) -> bool:
        return team in self.n_games_

    def expected(self, home: str, away: str) -> tuple[float, float]:
        i, j = self.teams_.index(home), self.teams_.index(away)
        hp = self.base_ + self.home_adv_ + self.off_[i] - self.def_[j]
        ap = self.base_ + self.off_[j] - self.def_[i]
        return float(hp), float(ap)

    def markets(self, home: str, away: str, spread_line: float | None = None, total_line: float | None = None):
        hp, ap = self.expected(home, away)
        margin, total = hp - ap, hp + ap
        out = [
            {
                "market": "h2h",
                "selection": "home",
                "line": None,
                "probability": float(norm.sf(0, margin, self.sd_margin_)),
            },
            {
                "market": "h2h",
                "selection": "away",
                "line": None,
                "probability": float(norm.cdf(0, margin, self.sd_margin_)),
            },
        ]
        if spread_line is not None and not np.isnan(spread_line):
            # home covers when margin + spread_line > 0
            p = float(norm.sf(-spread_line, margin, self.sd_margin_))
            out += [
                {"market": "spread", "selection": "home", "line": spread_line, "probability": p},
                {"market": "spread", "selection": "away", "line": -spread_line, "probability": 1 - p},
            ]
        if total_line is not None and not np.isnan(total_line):
            p = float(norm.sf(total_line, total, self.sd_total_))
            out += [
                {"market": "total", "selection": "over", "line": total_line, "probability": p},
                {"market": "total", "selection": "under", "line": total_line, "probability": 1 - p},
            ]
        return out, {"exp_home": hp, "exp_away": ap, "exp_margin": margin, "exp_total": total}


def settle(market: str, selection: str, line, home_pts: float, away_pts: float) -> bool | None:
    """None = push (stake returned), which is excluded from hit rates."""
    if market == "h2h":
        return (home_pts > away_pts) == (selection == "home")
    if market == "spread":
        diff = (home_pts - away_pts) if selection == "home" else (away_pts - home_pts)
        v = diff + line
        return None if v == 0 else v > 0
    if market == "total":
        t = home_pts + away_pts
        return None if t == line else (t > line if selection == "over" else t < line)
    raise ValueError(market)
