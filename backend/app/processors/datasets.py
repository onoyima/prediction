"""Load cached raw files into validated canonical frames."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from app.collectors import football_data_uk as fd_collect
from app.collectors import openfootball as of_collect
from app.processors import football_data_uk as fd
from app.processors import openfootball as of
from app.processors.validation import ValidationReport, validate_matches, validate_odds


def load_football_data_uk(
    raw_dir: Path, divisions: list[str], first_year: int, last_year: int
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    matches, odds, notes = [], [], []
    for div in divisions:
        for year in range(first_year, last_year + 1):
            code = fd_collect.season_code(year)
            path = raw_dir / fd_collect.SOURCE / code / f"{div}.csv"
            if not path.exists():
                notes.append(f"missing {path}")
                continue
            m, o = fd.load_file(path, code)
            matches.append(m)
            odds.append(o)
    if not matches:
        return pd.DataFrame(), pd.DataFrame(), notes
    m_all = pd.concat(matches, ignore_index=True)
    o_all = pd.concat(odds, ignore_index=True)
    m_clean, rep_m = validate_matches(m_all)
    o_clean, rep_o = validate_odds(o_all, m_clean)
    notes += [f"matches: {rep_m.summary()}", f"odds: {rep_o.summary()}"]
    return m_clean, o_clean, notes


def load_openfootball(
    raw_dir: Path, leagues: list[str], first_year: int, last_year: int
) -> tuple[pd.DataFrame, ValidationReport | None, list[str]]:
    frames, notes = [], []
    for league in leagues:
        for year in range(first_year, last_year + 1):
            slug = of_collect.season_slug(year)
            path = raw_dir / of_collect.SOURCE / slug / f"{league}.json"
            if not path.exists():
                notes.append(f"missing {path}")
                continue
            frames.append(of.load_file(path, league, slug))
    if not frames:
        return pd.DataFrame(), None, notes
    clean, rep = validate_matches(pd.concat(frames, ignore_index=True))
    notes.append(f"matches: {rep.summary()}")
    return clean, rep, notes
