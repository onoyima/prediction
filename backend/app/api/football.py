from __future__ import annotations

from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException
from models.football.dixon_coles import DixonColes
from models.football.markets import market_probabilities
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import models as m
from app.database.repository import matches_frame
from app.database.session import get_session
from app.predictions.selection import decide

router = APIRouter(prefix="/football", tags=["football"])
TRAINING_WINDOW = timedelta(days=3 * 365)


class PredictRequest(BaseModel):
    competition: str = "E0"
    home_team: str
    away_team: str
    as_of: datetime | None = None  # defaults to now; set to a past time to reproduce a prediction


@router.get("/competitions")
def competitions(session: Session = Depends(get_session)) -> list[dict]:
    rows = session.execute(select(m.Competition.code, m.Competition.name)).all()
    return [{"code": c, "name": n} for c, n in rows]


@router.post("/predict")
def predict(req: PredictRequest, session: Session = Depends(get_session)) -> dict:
    as_of = req.as_of or datetime.now(UTC)
    if as_of.tzinfo is None:
        as_of = as_of.replace(tzinfo=UTC)
    df = matches_frame(session, req.competition, as_of=as_of)
    if df.empty:
        raise HTTPException(404, f"no results stored for competition {req.competition}")
    df = df[df["kickoff_at"] >= as_of - TRAINING_WINDOW]
    if df.empty:
        raise HTTPException(404, "no results inside the training window before as_of")
    model = DixonColes().fit(df, reference_time=as_of)
    for team in (req.home_team, req.away_team):
        if not model.knows(team):
            raise HTTPException(422, f"no recent history for team '{team}' (rejected: insufficient data)")
    lam, mu = model.expected_goals(req.home_team, req.away_team)
    n_h, n_a = model.n_matches_[req.home_team], model.n_matches_[req.away_team]
    markets = []
    for mp in market_probabilities(model.score_matrix(req.home_team, req.away_team)):
        decision, tier, reasons = decide(mp["probability"], n_h, n_a)
        markets.append({**mp, "tier": tier, "decision": decision, "reasons": reasons})
    return {
        "model": "dixon_coles",
        "calibrated": False,
        "as_of": as_of.isoformat(),
        "training_matches": len(df),
        "expected_goals": {"home": lam, "away": mu},
        "markets": markets,
        "note": "Model estimates, not guarantees. Tiers are probability bands, not verified accuracy.",
    }
