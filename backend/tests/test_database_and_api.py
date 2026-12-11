from datetime import UTC, datetime

from app.collectors.base import store_raw
from app.database import models as m
from app.database.repository import load_matches, load_odds, matches_frame
from app.database.session import get_session
from app.main import app
from app.processors import football_data_uk as fd
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from .conftest import simulate_league


def _engine():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    m.Base.metadata.create_all(engine)
    return engine


def test_load_is_idempotent_and_keeps_lineage(sample_csv, tmp_path):
    engine = _engine()
    meta = store_raw("football-data.co.uk", "https://example/E0.csv", sample_csv.read_bytes(), tmp_path / "E0.csv")
    matches, odds = fd.load_file(sample_csv, "2324")
    for _ in range(2):
        with Session(engine) as s:
            ids = load_matches(s, matches, source_code="football-data.co.uk", raw_meta=meta)
            load_odds(s, odds, ids, source_code="football-data.co.uk")
            s.commit()
    with Session(engine) as s:
        assert s.scalar(select(func.count()).select_from(m.Fixture)) == 4
        assert s.scalar(select(func.count()).select_from(m.OddsSnapshot)) == len(odds)
        assert s.scalar(select(func.count()).select_from(m.RawFile)) == 1
        assert s.scalar(select(m.RawFile.sha256)) == meta.sha256
        # point-in-time query: before any result was known, nothing is returned
        assert matches_frame(s, "E0", as_of=datetime(2023, 8, 11, tzinfo=UTC)).empty
        assert len(matches_frame(s, "E0")) == 4


def test_predict_endpoint():
    engine = _engine()
    df, _ = simulate_league(n_teams=8, seasons=2, seed=8)
    df["competition"] = "SIM"
    with Session(engine) as s:
        load_matches(s, df, source_code="sim")
        s.commit()

    def session_override():
        with Session(engine) as s:
            yield s

    app.dependency_overrides[get_session] = session_override
    try:
        client = TestClient(app)
        assert client.get("/health").json() == {"status": "ok"}
        r = client.post(
            "/football/predict",
            json={"competition": "SIM", "home_team": "Team00", "away_team": "Team01", "as_of": "2021-01-01T00:00:00Z"},
        )
        assert r.status_code == 200, r.text
        body = r.json()
        p = {(x["market"], x["selection"]): x["probability"] for x in body["markets"] if x["line"] is None}
        assert abs(p[("1x2", "home")] + p[("1x2", "draw")] + p[("1x2", "away")] - 1) < 1e-9
        r = client.post(
            "/football/predict",
            json={"competition": "SIM", "home_team": "Nobody", "away_team": "Team01", "as_of": "2021-01-01T00:00:00Z"},
        )
        assert r.status_code == 422
    finally:
        app.dependency_overrides.clear()
