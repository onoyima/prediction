"""Basketball Elo with margin-of-victory multiplier and season-start regression (FiveThirtyEight-style)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import pandas as pd

INITIAL = 1505.0


def elo_prob(diff: float) -> float:
    return 1.0 / (1.0 + 10 ** (-diff / 400.0))


@dataclass
class BasketballElo:
    k: float = 20.0
    home_adv: float = 100.0
    season_regression: float = 0.25
    ratings: dict = field(default_factory=lambda: defaultdict(lambda: INITIAL))
    games: dict = field(default_factory=lambda: defaultdict(int))
    season: str | None = None

    def start_season(self, season: str) -> None:
        if self.season is not None and season != self.season:
            for t in list(self.ratings):
                self.ratings[t] = (1 - self.season_regression) * self.ratings[t] + self.season_regression * INITIAL
        self.season = season

    def predict(self, home: str, away: str) -> float:
        return elo_prob(self.ratings[home] + self.home_adv - self.ratings[away])

    def update(self, home: str, away: str, home_pts: float, away_pts: float) -> None:
        diff = self.ratings[home] + self.home_adv - self.ratings[away]
        p = elo_prob(diff)
        y = 1.0 if home_pts > away_pts else 0.0
        mov = abs(home_pts - away_pts)
        winner_diff = diff if y == 1 else -diff
        mult = ((mov + 3) ** 0.8) / (7.5 + 0.006 * winner_diff)
        delta = self.k * mult * (y - p)
        self.ratings[home] += delta
        self.ratings[away] -= delta
        self.games[home] += 1
        self.games[away] += 1


def run_sequential(games: pd.DataFrame, model: BasketballElo | None = None) -> pd.DataFrame:
    model = model or BasketballElo()
    out = []
    for g in games.itertuples(index=False):
        model.start_season(g.season)
        out.append(
            (g.match_id, model.predict(g.home_team, g.away_team), model.games[g.home_team], model.games[g.away_team])
        )
        model.update(g.home_team, g.away_team, g.home_points, g.away_points)
    res = pd.DataFrame(out, columns=["match_id", "elo_home_prob", "n_home", "n_away"])
    return games.merge(res, on="match_id")
