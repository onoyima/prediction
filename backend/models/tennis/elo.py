"""Surface-adjusted Elo for tennis.

* K-factor shrinks with experience: K = k_base / (n_matches + 5) ** 0.4 (FiveThirtyEight-style).
* Separate overall and per-surface ratings; the prediction rating is a blend.
* Ratings are updated *after* each match is predicted, so a sequential pass is
  naturally walk-forward. Walkovers are skipped; retirements update with half weight.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import pandas as pd

INITIAL = 1500.0


def elo_prob(ra: float, rb: float) -> float:
    return 1.0 / (1.0 + 10 ** ((rb - ra) / 400.0))


@dataclass
class TennisElo:
    k_base: float = 250.0
    surface_weight: float = 0.5  # 0 = overall only, 1 = surface only
    slam_multiplier: float = 1.1
    overall: dict = field(default_factory=lambda: defaultdict(lambda: INITIAL))
    surface: dict = field(default_factory=lambda: defaultdict(lambda: INITIAL))
    n: dict = field(default_factory=lambda: defaultdict(int))
    n_surface: dict = field(default_factory=lambda: defaultdict(int))

    def _k(self, count: int) -> float:
        return self.k_base / (count + 5) ** 0.4

    def rating(self, player, surface: str) -> float:
        return (1 - self.surface_weight) * self.overall[player] + self.surface_weight * self.surface[(player, surface)]

    def predict(self, p1, p2, surface: str) -> float:
        return elo_prob(self.rating(p1, surface), self.rating(p2, surface))

    def experience(self, player, surface: str) -> tuple[int, int]:
        return self.n[player], self.n_surface[(player, surface)]

    def update(self, p1, p2, surface: str, p1_won: bool, level: str = "", weight: float = 1.0) -> None:
        mult = (self.slam_multiplier if level == "G" else 1.0) * weight
        y = 1.0 if p1_won else 0.0
        e = elo_prob(self.overall[p1], self.overall[p2])
        k1, k2 = self._k(self.n[p1]) * mult, self._k(self.n[p2]) * mult
        self.overall[p1] += k1 * (y - e)
        self.overall[p2] -= k2 * (y - e)
        s1, s2 = (p1, surface), (p2, surface)
        es = elo_prob(self.surface[s1], self.surface[s2])
        ks1, ks2 = self._k(self.n_surface[s1]) * mult, self._k(self.n_surface[s2]) * mult
        self.surface[s1] += ks1 * (y - es)
        self.surface[s2] -= ks2 * (y - es)
        self.n[p1] += 1
        self.n[p2] += 1
        self.n_surface[s1] += 1
        self.n_surface[s2] += 1


def run_sequential(matches: pd.DataFrame, model: TennisElo | None = None) -> pd.DataFrame:
    """Predict every match before updating on it. Returns one row per match with p1 win probability."""
    model = model or TennisElo()
    out = []
    for r in matches.itertuples(index=False):
        p = model.predict(r.p1_id, r.p2_id, r.surface)
        n1, ns1 = model.experience(r.p1_id, r.surface)
        n2, ns2 = model.experience(r.p2_id, r.surface)
        out.append((r.match_id, p, n1, n2, ns1, ns2))
        if (r.p1_sets + r.p2_sets) > 0:  # skip walkovers
            model.update(r.p1_id, r.p2_id, r.surface, bool(r.p1_won), r.level, 1.0 if r.completed else 0.5)
    res = pd.DataFrame(out, columns=["match_id", "p1_prob", "p1_n", "p2_n", "p1_n_surface", "p2_n_surface"])
    return matches.merge(res, on="match_id")
