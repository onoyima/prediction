"""High-confidence selection engine (blueprint section 10).

Takes ensemble output (and optionally prices), applies the rejection rules and
returns every candidate with its decision and the reasons, so the system can
always explain why it selected or rejected an outcome. Nothing is forced into a
tier, and there is no daily quota.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.predictions.selection import SelectionRules, decide


def select(
    candidates: pd.DataFrame,
    rules: SelectionRules = SelectionRules(),
    probability_col: str = "ensemble",
) -> pd.DataFrame:
    """``candidates`` needs probability_col, n_home, n_away; optional: disagreement,
    market_probability, odds. Adds decision, tier, reasons, ev."""
    c = candidates.copy()
    if "odds" in c:
        c["ev"] = c[probability_col] * c["odds"] - 1
    else:
        c["ev"] = np.nan

    def opt(row, col):
        v = row.get(col) if hasattr(row, "get") else None
        return None if v is None or pd.isna(v) else float(v)

    out = []
    for _, r in c.iterrows():
        out.append(
            decide(
                float(r[probability_col]),
                int(r["n_home"]),
                int(r["n_away"]),
                opt(r, "market_probability"),
                rules,
                opt(r, "disagreement"),
                opt(r, "ev"),
            )
        )
    c["decision"] = [o[0] for o in out]
    c["tier"] = [o[1] for o in out]
    c["reasons"] = [o[2] for o in out]
    return c


def explain(row: pd.Series, probability_col: str = "ensemble") -> str:
    p = row[probability_col]
    head = f"{row['market']}:{row['selection']} p={p:.3f}"
    if row["decision"] == "selected":
        bits = [f"tier {row['tier']}"]
        if "disagreement" in row and not pd.isna(row["disagreement"]):
            bits.append(f"models agree within {row['disagreement']:.3f}")
        if not pd.isna(row.get("ev", np.nan)):
            bits.append(f"EV {row['ev']:+.1%}")
        return f"SELECTED {head} ({', '.join(bits)})"
    return f"REJECTED {head}: {', '.join(row['reasons'])}"
