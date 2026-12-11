"""Tiering and rejection rules (blueprint sections 3 and 10).

Tiers are *model probability* bands, not accuracy claims. Whether a tier's
selections actually win at the stated rate is measured separately in the
backtest (see ``app.evaluation.backtest.tier_report``).
"""

from __future__ import annotations

from dataclasses import dataclass

TIERS = (("A", 0.90, 0.98), ("B", 0.75, 0.90), ("C", 0.55, 0.75))


@dataclass(frozen=True)
class SelectionRules:
    min_team_matches: int = 15  # in the training window, each side
    max_market_disagreement: float = 0.08  # |model - de-vigged market| allowed
    min_probability: float = 0.55
    max_probability: float = 0.98  # above this the model is extrapolating; treat as suspect
    max_model_disagreement: float = 0.10  # max - min across independent models
    min_ev: float | None = None  # require EV at the available price (None = probability-only selection)


def tier_for(p: float) -> str | None:
    for name, lo, hi in TIERS:
        if lo <= p < hi:
            return name
    return None


def decide(
    probability: float,
    n_home: int,
    n_away: int,
    market_probability: float | None = None,
    rules: SelectionRules = SelectionRules(),
    model_disagreement: float | None = None,
    ev: float | None = None,
) -> tuple[str, str | None, list[str]]:
    """Return (decision, tier, reasons). decision is 'selected' or 'rejected'."""
    reasons = []
    if min(n_home, n_away) < rules.min_team_matches:
        reasons.append("insufficient_team_history")
    if probability < rules.min_probability:
        reasons.append("below_min_probability")
    if probability >= rules.max_probability:
        reasons.append("above_max_probability")
    if market_probability is not None and abs(probability - market_probability) > rules.max_market_disagreement:
        reasons.append("model_market_disagreement")
    if model_disagreement is not None and model_disagreement > rules.max_model_disagreement:
        reasons.append("models_disagree")
    if rules.min_ev is not None and (ev is None or ev < rules.min_ev):
        reasons.append("insufficient_value" if ev is not None else "no_price_available")
    tier = tier_for(probability)
    return ("rejected" if reasons else "selected"), tier, reasons
