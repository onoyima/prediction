from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.football import router as football_router
from app.database.session import init_db


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(title="Sports Intelligence", version="0.1.0", lifespan=lifespan)
app.include_router(football_router)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
