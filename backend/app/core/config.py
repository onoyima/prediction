"""Application settings, read from environment variables (or a .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    # PostgreSQL in docker-compose / production; SQLite works for quick local runs and tests.
    database_url: str = field(
        default_factory=lambda: _env("DATABASE_URL", f"sqlite:///{REPO_ROOT / 'data' / 'local.db'}")
    )
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", str(REPO_ROOT / "data"))))
    http_timeout_s: float = field(default_factory=lambda: float(_env("HTTP_TIMEOUT_S", "30")))
    # Optional API keys for later milestones. Never commit real values.
    odds_api_key: str | None = field(default_factory=lambda: os.environ.get("ODDS_API_KEY"))

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"


def get_settings() -> Settings:
    return Settings()
