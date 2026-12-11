"""Derive market probabilities from a correct-score probability matrix.

``matrix[i, j]`` = P(home scores i, away scores j).
"""

from __future__ import annotations

import numpy as np

OU_LINES = (0.5, 1.5, 2.5, 3.5, 4.5)


def market_probabilities(matrix: np.ndarray) -> list[dict]:
    i, j = np.indices(matrix.shape)
    total = i + j
    p_home = float(matrix[i > j].sum())
    p_draw = float(np.trace(matrix))
    p_away = float(matrix[i < j].sum())
    out = [
        {"market": "1x2", "selection": "home", "line": None, "probability": p_home},
        {"market": "1x2", "selection": "draw", "line": None, "probability": p_draw},
        {"market": "1x2", "selection": "away", "line": None, "probability": p_away},
        {"market": "dc", "selection": "1x", "line": None, "probability": p_home + p_draw},
        {"market": "dc", "selection": "x2", "line": None, "probability": p_draw + p_away},
        {"market": "dc", "selection": "12", "line": None, "probability": p_home + p_away},
    ]
    for line in OU_LINES:
        over = float(matrix[total > line].sum())
        out.append({"market": "ou", "selection": "over", "line": line, "probability": over})
        out.append({"market": "ou", "selection": "under", "line": line, "probability": 1 - over})
    btts = float(matrix[(i > 0) & (j > 0)].sum())
    out.append({"market": "btts", "selection": "yes", "line": None, "probability": btts})
    out.append({"market": "btts", "selection": "no", "line": None, "probability": 1 - btts})
    for side, goals in (("home", i), ("away", j)):
        for line in (0.5, 1.5):
            p = float(matrix[goals > line].sum())
            out.append({"market": f"{side}_goals", "selection": "over", "line": line, "probability": p})
            out.append({"market": f"{side}_goals", "selection": "under", "line": line, "probability": 1 - p})
    return out


def settle(market: str, selection: str, line: float | None, hg: int, ag: int) -> bool:
    """Did the selection win, given the final score?"""
    if market == "1x2":
        return {"home": hg > ag, "draw": hg == ag, "away": hg < ag}[selection]
    if market == "dc":
        return {"1x": hg >= ag, "x2": hg <= ag, "12": hg != ag}[selection]
    if market == "ou":
        return (hg + ag > line) if selection == "over" else (hg + ag < line)
    if market == "btts":
        return (hg > 0 and ag > 0) == (selection == "yes")
    if market in ("home_goals", "away_goals"):
        g = hg if market == "home_goals" else ag
        return (g > line) if selection == "over" else (g < line)
    raise ValueError(f"unknown market {market}")
