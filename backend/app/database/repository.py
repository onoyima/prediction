"""Idempotent loading of canonical frames into the database."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.collectors.base import RawFileMeta
from app.database import models as m
from app.processors.canonical import STAT_COLUMNS

SOURCES = {
    "football-data.co.uk": (
        "football-data.co.uk",
        "https://www.football-data.co.uk/",
        "Free for personal research; see site terms.",
    ),
    "openfootball": (
        "openfootball football.json",
        "https://github.com/openfootball/football.json",
        "CC0 public domain.",
    ),
}


def _get_or_create(session: Session, model, defaults: dict | None = None, **keys):
    obj = session.execute(select(model).filter_by(**keys)).scalar_one_or_none()
    if obj is None:
        obj = model(**keys, **(defaults or {}))
        session.add(obj)
        session.flush()
    return obj


def ensure_source(session: Session, code: str) -> m.DataSource:
    name, url, licence = SOURCES.get(code, (code, None, None))
    return _get_or_create(session, m.DataSource, {"name": name, "url": url, "licence_notes": licence}, code=code)


def record_raw_file(session: Session, source: m.DataSource, meta: RawFileMeta, row_count: int) -> m.RawFile:
    return _get_or_create(
        session,
        m.RawFile,
        {
            "source_id": source.id,
            "local_path": meta.local_path,
            "fetched_at": datetime.fromisoformat(meta.fetched_at),
            "row_count": row_count,
        },
        url=meta.url,
        sha256=meta.sha256,
    )


def load_matches(
    session: Session,
    matches: pd.DataFrame,
    *,
    source_code: str,
    raw_meta: RawFileMeta | None = None,
    competition_names: dict[str, str] | None = None,
) -> dict[str, int]:
    """Insert matches (and results, stats). Returns match_id -> fixture.id. Existing fixtures are kept."""
    football = _get_or_create(session, m.Sport, {"name": "Football"}, code="football")
    source = ensure_source(session, source_code)
    raw = record_raw_file(session, source, raw_meta, len(matches)) if raw_meta else None
    ids: dict[str, int] = {}
    teams: dict[str, int] = {}
    seasons: dict[tuple[str, str], int] = {}

    def team_id(name: str) -> int:
        if name not in teams:
            teams[name] = _get_or_create(session, m.Team, sport_id=football.id, name=name).id
        return teams[name]

    def season_id(comp: str, season: str) -> int:
        key = (comp, season)
        if key not in seasons:
            c = _get_or_create(
                session,
                m.Competition,
                {"name": (competition_names or {}).get(comp, comp)},
                sport_id=football.id,
                code=comp,
            )
            seasons[key] = _get_or_create(session, m.Season, competition_id=c.id, code=season).id
        return seasons[key]

    for row in matches.itertuples(index=False):
        sid, hid, aid = season_id(row.competition, row.season), team_id(row.home_team), team_id(row.away_team)
        kickoff = row.kickoff_at.to_pydatetime()
        fx = session.execute(
            select(m.Fixture).filter_by(season_id=sid, home_team_id=hid, away_team_id=aid, kickoff_at=kickoff)
        ).scalar_one_or_none()
        if fx is None:
            fx = m.Fixture(
                season_id=sid,
                home_team_id=hid,
                away_team_id=aid,
                kickoff_at=kickoff,
                kickoff_time_known=bool(row.kickoff_time_known),
                source_id=source.id,
                raw_file_id=raw.id if raw else None,
            )
            session.add(fx)
            session.flush()
            session.add(
                m.MatchResult(
                    fixture_id=fx.id,
                    home_goals=int(row.fthg),
                    away_goals=int(row.ftag),
                    ht_home_goals=None if pd.isna(row.hthg) else int(row.hthg),
                    ht_away_goals=None if pd.isna(row.htag) else int(row.htag),
                    available_at=row.result_available_at.to_pydatetime(),
                )
            )
            for stat in STAT_COLUMNS:
                for side in ("home", "away"):
                    val = getattr(row, f"{side}_{stat}", None)
                    if val is not None and not pd.isna(val):
                        session.add(
                            m.MatchStatistic(
                                fixture_id=fx.id,
                                side=side,
                                stat=stat,
                                value=float(val),
                                available_at=row.result_available_at.to_pydatetime(),
                            )
                        )
        ids[row.match_id] = fx.id
    session.flush()
    return ids


def load_odds(session: Session, odds: pd.DataFrame, fixture_ids: dict[str, int], *, source_code: str) -> int:
    source = ensure_source(session, source_code)
    books: dict[str, int] = {}
    existing = set()
    fx_ids = list({fixture_ids[mid] for mid in odds["match_id"].unique() if mid in fixture_ids})
    if fx_ids:
        q = select(
            m.OddsSnapshot.fixture_id,
            m.OddsSnapshot.bookmaker_id,
            m.OddsSnapshot.market,
            m.OddsSnapshot.selection,
            m.OddsSnapshot.line,
            m.OddsSnapshot.snapshot_type,
        ).where(m.OddsSnapshot.fixture_id.in_(fx_ids))
        existing = {tuple(r) for r in session.execute(q)}
    rows = []
    for r in odds.itertuples(index=False):
        if r.match_id not in fixture_ids:
            continue
        if r.bookmaker not in books:
            books[r.bookmaker] = _get_or_create(session, m.Bookmaker, {"name": r.bookmaker}, code=r.bookmaker).id
        line = None if pd.isna(r.line) else float(r.line)
        key = (fixture_ids[r.match_id], books[r.bookmaker], r.market, r.selection, line, r.snapshot_type)
        if key in existing:
            continue
        existing.add(key)
        rows.append(
            {
                "fixture_id": key[0],
                "bookmaker_id": key[1],
                "market": r.market,
                "selection": r.selection,
                "line": line,
                "decimal_odds": float(r.decimal_odds),
                "snapshot_type": r.snapshot_type,
                "available_at": r.available_at.to_pydatetime(),
                "available_at_estimated": bool(r.available_at_estimated),
                "source_id": source.id,
            }
        )
    if rows:
        session.execute(m.OddsSnapshot.__table__.insert(), rows)
    return len(rows)


def matches_frame(session: Session, competition_code: str, as_of: datetime | None = None) -> pd.DataFrame:
    """Completed matches for one competition, as a canonical frame, limited to results known at ``as_of``."""
    home = m.Team.__table__.alias("home")
    away = m.Team.__table__.alias("away")
    q = (
        select(
            m.Fixture.kickoff_at,
            home.c.name.label("home_team"),
            away.c.name.label("away_team"),
            m.MatchResult.home_goals.label("fthg"),
            m.MatchResult.away_goals.label("ftag"),
            m.MatchResult.available_at.label("result_available_at"),
        )
        .join(m.MatchResult, m.MatchResult.fixture_id == m.Fixture.id)
        .join(m.Season, m.Season.id == m.Fixture.season_id)
        .join(m.Competition, m.Competition.id == m.Season.competition_id)
        .join(home, home.c.id == m.Fixture.home_team_id)
        .join(away, away.c.id == m.Fixture.away_team_id)
        .where(m.Competition.code == competition_code)
    )
    if as_of is not None:
        q = q.where(m.MatchResult.available_at <= as_of)
    df = pd.DataFrame(session.execute(q).all())
    if df.empty:
        return df
    for col in ("kickoff_at", "result_available_at"):
        df[col] = pd.to_datetime(df[col], utc=True)
    return df.sort_values("kickoff_at").reset_index(drop=True)
