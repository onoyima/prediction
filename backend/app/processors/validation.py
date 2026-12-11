"""Data validation for canonical football frames.

Errors are rows that must not be used (they are removed and reported).
Warnings are suspicious but plausible values that are kept and reported.
Kept deliberately dependency-free; Pandera can replace it later if useful.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class ValidationReport:
    n_input: int = 0
    n_valid: int = 0
    errors: dict[str, int] = field(default_factory=dict)
    warnings: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def summary(self) -> str:
        parts = [f"{self.n_valid}/{self.n_input} rows valid"]
        parts += [f"ERROR {k}: {v}" for k, v in self.errors.items()]
        parts += [f"warn {k}: {v}" for k, v in self.warnings.items()]
        return "; ".join(parts)


def _flag(report: dict[str, int], name: str, mask: pd.Series) -> pd.Series:
    n = int(mask.sum())
    if n:
        report[name] = report.get(name, 0) + n
    return mask


def validate_matches(df: pd.DataFrame) -> tuple[pd.DataFrame, ValidationReport]:
    rep = ValidationReport(n_input=len(df))
    bad = pd.Series(False, index=df.index)
    bad |= _flag(
        rep.errors, "missing_required", df[["match_id", "kickoff_at", "home_team", "away_team"]].isna().any(axis=1)
    )
    bad |= _flag(rep.errors, "same_team_both_sides", df["home_team"] == df["away_team"])
    bad |= _flag(rep.errors, "negative_goals", (df["fthg"] < 0) | (df["ftag"] < 0))
    ht_known = df["hthg"].notna() & df["htag"].notna()
    bad |= _flag(
        rep.errors, "half_time_exceeds_full_time", ht_known & ((df["hthg"] > df["fthg"]) | (df["htag"] > df["ftag"]))
    )
    bad |= _flag(rep.errors, "result_before_kickoff", df["result_available_at"] <= df["kickoff_at"])
    bad |= _flag(rep.errors, "duplicate_match_id", df["match_id"].duplicated(keep="first"))
    # A team playing twice on the same calendar day is almost always a data error.
    day = df["kickoff_at"].dt.strftime("%Y-%m-%d")
    long = pd.concat(
        [
            pd.DataFrame({"idx": df.index, "team": df["home_team"], "day": day, "comp": df["competition"]}),
            pd.DataFrame({"idx": df.index, "team": df["away_team"], "day": day, "comp": df["competition"]}),
        ]
    )
    dup_idx = long[long.duplicated(subset=["team", "day", "comp"], keep="first")]["idx"]
    bad |= _flag(rep.errors, "team_twice_same_day", df.index.isin(dup_idx))
    _flag(rep.warnings, "high_scoring_10plus", (df["fthg"] + df["ftag"]) >= 10)
    _flag(rep.warnings, "kickoff_time_unknown", ~df["kickoff_time_known"].astype(bool))
    clean = df.loc[~bad].copy()
    rep.n_valid = len(clean)
    return clean, rep


def validate_odds(odds: pd.DataFrame, matches: pd.DataFrame) -> tuple[pd.DataFrame, ValidationReport]:
    rep = ValidationReport(n_input=len(odds))
    bad = pd.Series(False, index=odds.index)
    bad |= _flag(rep.errors, "odds_not_above_1", ~(odds["decimal_odds"] > 1.0))
    bad |= _flag(rep.errors, "unknown_match", ~odds["match_id"].isin(matches["match_id"]))
    kickoff = odds["match_id"].map(matches.set_index("match_id")["kickoff_at"])
    bad |= _flag(
        rep.errors, "pre_match_odds_after_kickoff", (odds["snapshot_type"] != "live") & (odds["available_at"] > kickoff)
    )
    _flag(rep.warnings, "extreme_odds_over_100", odds["decimal_odds"] > 100)
    clean = odds.loc[~bad].copy()
    # Overround sanity per complete 1X2 book.
    # market_max combines the best price from many books, so it can legitimately sum below 1.
    x = clean[(clean["market"] == "1x2") & (clean["bookmaker"] != "market_max")]
    book = x.groupby(["match_id", "bookmaker", "snapshot_type"])["decimal_odds"].agg(
        n="count", overround=lambda s: (1 / s).sum()
    )
    book = book[book["n"] == 3]
    _flag(rep.warnings, "1x2_overround_below_1 (arbitrage/error)", book["overround"] < 1.0)
    _flag(rep.warnings, "1x2_overround_above_1.25", book["overround"] > 1.25)
    rep.n_valid = len(clean)
    return clean, rep
