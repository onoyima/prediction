"""Parse football-data.co.uk CSVs into the canonical match and odds frames."""

from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np
import pandas as pd

from app.processors.canonical import MATCH_COLUMNS, ODDS_COLUMNS, STAT_COLUMNS, make_match_id

SOURCE = "football-data.co.uk"
# The site publishes kick-off times in UK time.
SOURCE_TZ = "Europe/London"
MATCH_DURATION = pd.Timedelta(hours=2, minutes=30)  # kickoff -> result known (conservative)

BOOKMAKER_ALIASES = {
    "B365": "bet365",
    "BW": "bet_and_win",
    "IW": "interwetten",
    "PS": "pinnacle",
    "P": "pinnacle",
    "WH": "william_hill",
    "VC": "vc_bet",
    "LB": "ladbrokes",
    "Max": "market_max",
    "Avg": "market_avg",
    "BbMx": "market_max",
    "BbAv": "market_avg",
}
_BK = "B365|BW|IW|PS|WH|VC|LB|Max|Avg|BbMx|BbAv"
RE_1X2 = re.compile(rf"^({_BK})(C?)([HDA])$")
RE_OU = re.compile(r"^(B365|P|Max|Avg|BbMx|BbAv)(C?)([<>])2\.5$")
RE_AH = re.compile(r"^(B365|P|Max|Avg|BbMx|BbAv)(C?)AH([HA])$")
SEL_1X2 = {"H": "home", "D": "draw", "A": "away"}


def read_csv(path_or_bytes: Path | bytes) -> pd.DataFrame:
    data = path_or_bytes if isinstance(path_or_bytes, bytes) else Path(path_or_bytes).read_bytes()
    for enc in ("utf-8-sig", "latin-1"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    df = pd.read_csv(io.StringIO(text), on_bad_lines="skip")
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]
    return df.dropna(how="all")


def _parse_kickoff(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    dates = pd.to_datetime(df["Date"].astype(str).str.strip(), dayfirst=True, format="mixed", errors="coerce")
    has_time = "Time" in df.columns
    if has_time:
        times = df["Time"].astype(str).str.strip()
        valid = times.str.fullmatch(r"\d{1,2}:\d{2}")
        local = pd.to_datetime(dates.dt.strftime("%Y-%m-%d") + " " + times.where(valid, "00:00"), errors="coerce")
        known = valid.fillna(False)
    else:
        local = dates
        known = pd.Series(False, index=df.index)
    utc = local.dt.tz_localize(SOURCE_TZ, ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC")
    return utc, known.astype(bool)


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows lacking a parseable date, teams or numeric full-time score (deterministic)."""
    df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]).copy()
    goals_ok = pd.to_numeric(df["FTHG"], errors="coerce").notna() & pd.to_numeric(df["FTAG"], errors="coerce").notna()
    kickoff, _ = _parse_kickoff(df)
    return df.loc[goals_ok & kickoff.notna()]


def parse_matches(df: pd.DataFrame, season: str) -> pd.DataFrame:
    """Canonical matches frame. Rows lacking a date, teams or full-time score are dropped."""
    df = clean_raw(df)
    kickoff, known = _parse_kickoff(df)
    out = pd.DataFrame(
        {
            "source": SOURCE,
            "competition": df["Div"].astype(str).str.strip(),
            "season": season,
            "kickoff_at": kickoff,
            "kickoff_time_known": known,
            "home_team": df["HomeTeam"].astype(str).str.strip(),
            "away_team": df["AwayTeam"].astype(str).str.strip(),
            "fthg": pd.to_numeric(df["FTHG"], errors="coerce"),
            "ftag": pd.to_numeric(df["FTAG"], errors="coerce"),
            "hthg": pd.to_numeric(df.get("HTHG"), errors="coerce") if "HTHG" in df else np.nan,
            "htag": pd.to_numeric(df.get("HTAG"), errors="coerce") if "HTAG" in df else np.nan,
        },
        index=df.index,
    )
    # When the kick-off time is unknown we only know the date: assume the result is
    # available at the end of that local day, never earlier.
    end_of_day = (out["kickoff_at"].dt.tz_convert(SOURCE_TZ).dt.normalize() + pd.Timedelta(days=1)).dt.tz_convert("UTC")
    out["result_available_at"] = np.where(out["kickoff_time_known"], out["kickoff_at"] + MATCH_DURATION, end_of_day)
    out["result_available_at"] = pd.to_datetime(out["result_available_at"], utc=True)
    out["match_id"] = [
        make_match_id(c, season, k.strftime("%Y-%m-%d"), h, a)
        for c, k, h, a in zip(out["competition"], out["kickoff_at"], out["home_team"], out["away_team"])
    ]
    for stat, (hc, ac) in STAT_COLUMNS.items():
        out[f"home_{stat}"] = pd.to_numeric(df[hc], errors="coerce") if hc in df else np.nan
        out[f"away_{stat}"] = pd.to_numeric(df[ac], errors="coerce") if ac in df else np.nan
    for col in ("fthg", "ftag"):
        out[col] = out[col].astype(int)
    extra = [c for c in out.columns if c not in MATCH_COLUMNS]
    return out[MATCH_COLUMNS + extra].reset_index(drop=True)


def parse_odds(df: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Long-format odds. ``matches`` must come from ``parse_matches`` on the same frame.

    Timing: "pre_match" prices were collected some time before kick-off (the site says
    Friday/Tuesday afternoons) and "closing" prices at kick-off. Neither has an exact
    timestamp, so both get the latest moment they could have been observed
    (kick-off) and are flagged as estimated. A model that predicts at time T may use
    a price only if ``available_at <= T``.
    """
    df = clean_raw(df)
    if len(df) != len(matches):
        raise ValueError("odds frame and matches frame are misaligned")
    ids = matches["match_id"].to_numpy()
    avail = matches["kickoff_at"].to_numpy()
    frames = []

    def add(col: str, bk: str, closing: bool, market: str, selection: str, line) -> None:
        odds = pd.to_numeric(df[col], errors="coerce").to_numpy()
        line_arr = (
            pd.to_numeric(df[line], errors="coerce").to_numpy() if isinstance(line, str) else np.full(len(df), line)
        )
        frames.append(
            pd.DataFrame(
                {
                    "match_id": ids,
                    "bookmaker": BOOKMAKER_ALIASES[bk],
                    "market": market,
                    "selection": selection,
                    "line": line_arr,
                    "decimal_odds": odds,
                    "snapshot_type": "closing" if closing else "pre_match",
                    "available_at": avail,
                    "available_at_estimated": True,
                }
            )
        )

    for col in df.columns:
        if m := RE_1X2.match(col):
            add(col, m[1], m[2] == "C", "1x2", SEL_1X2[m[3]], np.nan)
        elif m := RE_OU.match(col):
            add(col, m[1], m[2] == "C", "ou", "over" if m[3] == ">" else "under", 2.5)
        elif m := RE_AH.match(col):
            closing = m[2] == "C"
            line_col = next((c for c in (["AHCh"] if closing else ["AHh", "BbAHh"]) if c in df.columns), None)
            if line_col is None:
                continue
            # AH line is quoted from the home side; away line is its negation.
            add(col, m[1], closing, "ah", "home" if m[3] == "H" else "away", line_col)
            if m[3] == "A":
                frames[-1]["line"] = -frames[-1]["line"]
    if not frames:
        return pd.DataFrame(columns=ODDS_COLUMNS)
    odds = pd.concat(frames, ignore_index=True)
    odds = odds[np.isfinite(odds["decimal_odds"]) & (odds["decimal_odds"] > 1.0)]
    # Legacy "BbMx/BbAv" and modern "Max/Avg" never co-exist in one file, but guard anyway.
    odds = odds.drop_duplicates(subset=["match_id", "bookmaker", "market", "selection", "line", "snapshot_type"])
    odds["available_at"] = pd.to_datetime(odds["available_at"], utc=True)
    return odds[ODDS_COLUMNS].reset_index(drop=True)


def load_file(path: Path, season: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = read_csv(path)
    matches = parse_matches(raw, season)
    return matches, parse_odds(raw, matches)
