"""Core relational schema (Milestone 1 subset of the blueprint, section 12).

Leakage-safety convention
-------------------------
Every record whose value depends on *when* it was observed carries an
``available_at`` timestamp: the earliest moment that information could
have been known. Anything that reproduces a historical prediction must
filter on ``available_at <= prediction_time``. Where a source only gives
an approximate time (e.g. "odds collected on the Friday before"), the
value is stored conservatively and ``available_at_estimated`` is set.

Tables for players, injuries, lineups, news, weather and the ML registry
are left for later milestones; the shape here is designed to extend.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


# --------------------------------------------------------------------------- reference data


class Sport(Base):
    __tablename__ = "sports"
    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(32), unique=True)  # football, basketball, tennis
    name: Mapped[str] = mapped_column(String(64))


class DataSource(Base, TimestampMixin):
    __tablename__ = "data_sources"
    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(64), unique=True)  # e.g. football-data.co.uk
    name: Mapped[str] = mapped_column(String(128))
    url: Mapped[str | None] = mapped_column(String(512))
    licence_notes: Mapped[str | None] = mapped_column(String(1024))


class RawFile(Base, TimestampMixin):
    """Lineage for every ingested file, so any dataset can be rebuilt byte-for-byte."""

    __tablename__ = "raw_files"
    id: Mapped[int] = mapped_column(primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("data_sources.id"))
    url: Mapped[str] = mapped_column(String(512))
    local_path: Mapped[str] = mapped_column(String(512))
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    row_count: Mapped[int] = mapped_column(Integer)
    __table_args__ = (UniqueConstraint("url", "sha256"),)


class Competition(Base):
    __tablename__ = "competitions"
    id: Mapped[int] = mapped_column(primary_key=True)
    sport_id: Mapped[int] = mapped_column(ForeignKey("sports.id"))
    code: Mapped[str] = mapped_column(String(32))  # e.g. E0 (Premier League)
    name: Mapped[str] = mapped_column(String(128))
    country: Mapped[str | None] = mapped_column(String(64))
    __table_args__ = (UniqueConstraint("sport_id", "code"),)


class Season(Base):
    __tablename__ = "seasons"
    id: Mapped[int] = mapped_column(primary_key=True)
    competition_id: Mapped[int] = mapped_column(ForeignKey("competitions.id"))
    code: Mapped[str] = mapped_column(String(16))  # e.g. 2324
    start_date: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    end_date: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (UniqueConstraint("competition_id", "code"),)


class Team(Base):
    __tablename__ = "teams"
    id: Mapped[int] = mapped_column(primary_key=True)
    sport_id: Mapped[int] = mapped_column(ForeignKey("sports.id"))
    name: Mapped[str] = mapped_column(String(128))
    __table_args__ = (UniqueConstraint("sport_id", "name"),)


# --------------------------------------------------------------------------- events


class Fixture(Base, TimestampMixin):
    __tablename__ = "fixtures"
    id: Mapped[int] = mapped_column(primary_key=True)
    season_id: Mapped[int] = mapped_column(ForeignKey("seasons.id"), index=True)
    home_team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"))
    away_team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"))
    kickoff_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    kickoff_time_known: Mapped[bool] = mapped_column(Boolean, default=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("data_sources.id"))
    raw_file_id: Mapped[int | None] = mapped_column(ForeignKey("raw_files.id"))
    result: Mapped[MatchResult | None] = relationship(back_populates="fixture", uselist=False)
    __table_args__ = (UniqueConstraint("season_id", "home_team_id", "away_team_id", "kickoff_at"),)


class MatchResult(Base):
    __tablename__ = "match_results"
    fixture_id: Mapped[int] = mapped_column(ForeignKey("fixtures.id"), primary_key=True)
    home_goals: Mapped[int] = mapped_column(Integer)
    away_goals: Mapped[int] = mapped_column(Integer)
    ht_home_goals: Mapped[int | None] = mapped_column(Integer)
    ht_away_goals: Mapped[int | None] = mapped_column(Integer)
    # A result is only known after the match ends.
    available_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    fixture: Mapped[Fixture] = relationship(back_populates="result")


class MatchStatistic(Base):
    """Post-match team statistics (shots, corners, cards...). Long format so new stats need no migration."""

    __tablename__ = "match_statistics"
    id: Mapped[int] = mapped_column(primary_key=True)
    fixture_id: Mapped[int] = mapped_column(ForeignKey("fixtures.id"), index=True)
    side: Mapped[str] = mapped_column(String(4))  # home / away
    stat: Mapped[str] = mapped_column(String(32))  # shots, shots_on_target, corners, fouls, yellow, red
    value: Mapped[float] = mapped_column(Float)
    available_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    __table_args__ = (UniqueConstraint("fixture_id", "side", "stat"),)


# --------------------------------------------------------------------------- odds


class Bookmaker(Base):
    __tablename__ = "bookmakers"
    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(32), unique=True)  # b365, pinnacle, market_avg...
    name: Mapped[str] = mapped_column(String(128))


class OddsSnapshot(Base):
    """One price for one selection at one moment. Never updated in place: new prices are new rows."""

    __tablename__ = "odds_snapshots"
    id: Mapped[int] = mapped_column(primary_key=True)
    fixture_id: Mapped[int] = mapped_column(ForeignKey("fixtures.id"), index=True)
    bookmaker_id: Mapped[int] = mapped_column(ForeignKey("bookmakers.id"))
    market: Mapped[str] = mapped_column(String(32))  # 1x2, ou, ah
    selection: Mapped[str] = mapped_column(String(16))  # home/draw/away, over/under
    line: Mapped[float | None] = mapped_column(Float)  # 2.5 for OU, handicap for AH
    decimal_odds: Mapped[float] = mapped_column(Float)
    snapshot_type: Mapped[str] = mapped_column(String(16))  # opening, pre_match, closing, live
    available_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    available_at_estimated: Mapped[bool] = mapped_column(Boolean, default=False)
    source_id: Mapped[int] = mapped_column(ForeignKey("data_sources.id"))
    __table_args__ = (UniqueConstraint("fixture_id", "bookmaker_id", "market", "selection", "line", "snapshot_type"),)


# --------------------------------------------------------------------------- models & predictions


class ModelVersion(Base, TimestampMixin):
    __tablename__ = "model_versions"
    id: Mapped[int] = mapped_column(primary_key=True)
    sport_id: Mapped[int] = mapped_column(ForeignKey("sports.id"))
    name: Mapped[str] = mapped_column(String(64))  # dixon_coles
    version: Mapped[str] = mapped_column(String(32))
    params: Mapped[dict] = mapped_column(JSON, default=dict)
    code_ref: Mapped[str | None] = mapped_column(String(64))  # git commit
    status: Mapped[str] = mapped_column(String(16), default="candidate")  # candidate/production/retired
    __table_args__ = (UniqueConstraint("sport_id", "name", "version"),)


class PredictionRun(Base, TimestampMixin):
    __tablename__ = "prediction_runs"
    id: Mapped[int] = mapped_column(primary_key=True)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id"))
    kind: Mapped[str] = mapped_column(String(16))  # backtest / live / paper
    as_of: Mapped[datetime] = mapped_column(DateTime(timezone=True))  # information cut-off
    training_window: Mapped[dict] = mapped_column(JSON, default=dict)
    input_fingerprint: Mapped[str | None] = mapped_column(String(64))  # hash of the training data


class Prediction(Base, TimestampMixin):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("prediction_runs.id"), index=True)
    fixture_id: Mapped[int] = mapped_column(ForeignKey("fixtures.id"), index=True)
    market: Mapped[str] = mapped_column(String(32))
    selection: Mapped[str] = mapped_column(String(16))
    line: Mapped[float | None] = mapped_column(Float)
    probability: Mapped[float] = mapped_column(Float)
    tier: Mapped[str | None] = mapped_column(String(1))  # A/B/C, null = not selected
    decision: Mapped[str] = mapped_column(String(16))  # selected / rejected / info
    reasons: Mapped[list] = mapped_column(JSON, default=list)
    odds_snapshot_id: Mapped[int | None] = mapped_column(ForeignKey("odds_snapshots.id"))
    outcome: Mapped[bool | None] = mapped_column(Boolean)  # filled once the result is known


class PaperBet(Base, TimestampMixin):
    __tablename__ = "paper_bets"
    id: Mapped[int] = mapped_column(primary_key=True)
    prediction_id: Mapped[int] = mapped_column(ForeignKey("predictions.id"))
    stake: Mapped[float] = mapped_column(Float)
    decimal_odds: Mapped[float] = mapped_column(Float)
    settled_pnl: Mapped[float | None] = mapped_column(Float)
