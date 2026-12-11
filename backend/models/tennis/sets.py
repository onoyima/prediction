"""Set-score distributions from a match-win probability (independent, identically distributed sets)."""

from __future__ import annotations

from scipy.optimize import brentq


def match_prob_from_set(s: float, best_of: int) -> float:
    if best_of == 5:
        return s**3 * (1 + 3 * (1 - s) + 6 * (1 - s) ** 2)
    return s**2 * (1 + 2 * (1 - s))


def set_prob_from_match(p: float, best_of: int) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return brentq(lambda s: match_prob_from_set(s, best_of) - p, 1e-9, 1 - 1e-9)


def set_score_distribution(p_match: float, best_of: int = 3) -> dict[str, float]:
    """P(final set score) from player 1's perspective, e.g. {'2-0': .., '2-1': .., '1-2': .., '0-2': ..}."""
    s = set_prob_from_match(p_match, best_of)
    q = 1 - s
    if best_of == 5:
        return {
            "3-0": s**3,
            "3-1": 3 * s**3 * q,
            "3-2": 6 * s**3 * q**2,
            "2-3": 6 * q**3 * s**2,
            "1-3": 3 * q**3 * s,
            "0-3": q**3,
        }
    return {"2-0": s**2, "2-1": 2 * s**2 * q, "1-2": 2 * q**2 * s, "0-2": q**2}


def set_markets(p_match: float, best_of: int = 3) -> list[dict]:
    d = set_score_distribution(p_match, best_of)
    need = 3 if best_of == 5 else 2
    out = [
        {"market": "match_winner", "selection": "p1", "line": None, "probability": p_match},
        {"market": "match_winner", "selection": "p2", "line": None, "probability": 1 - p_match},
    ]
    # first set
    s = set_prob_from_match(p_match, best_of)
    out += [
        {"market": "first_set", "selection": "p1", "line": None, "probability": s},
        {"market": "first_set", "selection": "p2", "line": None, "probability": 1 - s},
    ]
    # total sets
    min_sets = need
    p_min = d[f"{need}-0"] + d[f"0-{need}"]
    out += [
        {"market": "total_sets", "selection": "under", "line": min_sets + 0.5, "probability": p_min},
        {"market": "total_sets", "selection": "over", "line": min_sets + 0.5, "probability": 1 - p_min},
    ]
    # set handicap -1.5 for p1 (wins by 2+ sets)
    p1_by2 = sum(v for k, v in d.items() if int(k[0]) - int(k[2]) >= 2)
    p2_by2 = sum(v for k, v in d.items() if int(k[2]) - int(k[0]) >= 2)
    out += [
        {"market": "set_handicap", "selection": "p1", "line": -1.5, "probability": p1_by2},
        {"market": "set_handicap", "selection": "p2", "line": -1.5, "probability": p2_by2},
    ]
    for k, v in d.items():
        out.append({"market": "set_score", "selection": k, "line": None, "probability": v})
    return out


def settle(market: str, selection: str, line, p1_sets: int, p2_sets: int, p1_first_set: bool | None = None) -> bool:
    if market == "match_winner":
        return (p1_sets > p2_sets) == (selection == "p1")
    if market == "first_set":
        if p1_first_set is None:
            raise ValueError("first-set result unknown")
        return bool(p1_first_set) == (selection == "p1")
    if market == "total_sets":
        total = p1_sets + p2_sets
        return total > line if selection == "over" else total < line
    if market == "set_handicap":
        diff = p1_sets - p2_sets if selection == "p1" else p2_sets - p1_sets
        return diff + line > 0
    if market == "set_score":
        return selection == f"{p1_sets}-{p2_sets}"
    raise ValueError(market)
