from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from app.processors.canonical import make_match_id

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def sample_csv() -> Path:
    return FIXTURES / "E0_sample.csv"


def simulate_league(
    n_teams: int = 12,
    seasons: int = 4,
    home_adv: float = 0.3,
    rho: float = -0.08,
    seed: int = 0,
) -> tuple[pd.DataFrame, dict]:
    """Double round-robin seasons drawn from a known Dixon-Coles-like process."""
    rng = np.random.default_rng(seed)
    teams = [f"Team{i:02d}" for i in range(n_teams)]
    att = rng.normal(0, 0.3, n_teams)
    att -= att.mean()
    dfc = rng.normal(0, 0.3, n_teams)
    rows = []
    t0 = pd.Timestamp("2018-08-01 15:00", tz="UTC")
    day = 0
    for s in range(seasons):
        fixtures = [(h, a) for h in range(n_teams) for a in range(n_teams) if h != a]
        rng.shuffle(fixtures)
        per_round = n_teams // 2
        for k in range(0, len(fixtures), per_round):
            kickoff = t0 + pd.Timedelta(days=day)
            for h, a in fixtures[k : k + per_round]:
                lam = np.exp(att[h] - dfc[a] + home_adv)
                mu = np.exp(att[a] - dfc[h])
                rows.append(
                    {
                        "match_id": make_match_id("SIM", str(s), str(kickoff.date()), teams[h], teams[a])
                        + f"{len(rows)}",
                        "source": "sim",
                        "competition": "SIM",
                        "season": str(s),
                        "kickoff_at": kickoff,
                        "kickoff_time_known": True,
                        "home_team": teams[h],
                        "away_team": teams[a],
                        "fthg": int(rng.poisson(lam)),
                        "ftag": int(rng.poisson(mu)),
                        "hthg": np.nan,
                        "htag": np.nan,
                        "result_available_at": kickoff + pd.Timedelta(hours=2),
                    }
                )
            day += 3
        day += 60
    return pd.DataFrame(rows), {"teams": teams, "attack": att, "defence": dfc, "home_adv": home_adv}
