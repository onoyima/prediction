"""Download helpers that keep an immutable, hashed copy of every raw file.

Raw files are never edited. Each download writes ``<file>`` plus
``<file>.meta.json`` (url, fetched_at, sha256) so that a processed dataset
can always be traced back to, and rebuilt from, the exact bytes it came from.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx

USER_AGENT = "sports-intelligence-research/0.1 (personal research; respectful rate)"


@dataclass(frozen=True)
class RawFileMeta:
    source: str
    url: str
    local_path: str
    sha256: str
    fetched_at: str  # ISO-8601 UTC
    size_bytes: int


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_meta(path: Path) -> RawFileMeta | None:
    meta_path = path.with_name(path.name + ".meta.json")
    if not meta_path.exists():
        return None
    return RawFileMeta(**json.loads(meta_path.read_text()))


def store_raw(source: str, url: str, data: bytes, path: Path) -> RawFileMeta:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    meta = RawFileMeta(
        source=source,
        url=url,
        local_path=str(path),
        sha256=sha256_bytes(data),
        fetched_at=datetime.now(UTC).isoformat(),
        size_bytes=len(data),
    )
    path.with_name(path.name + ".meta.json").write_text(json.dumps(asdict(meta), indent=2))
    return meta


def fetch(
    source: str,
    url: str,
    path: Path,
    *,
    refresh: bool = False,
    timeout_s: float = 30.0,
    client: httpx.Client | None = None,
) -> RawFileMeta:
    """Download ``url`` to ``path`` unless a cached copy exists (or ``refresh``)."""
    if path.exists() and not refresh:
        meta = read_meta(path)
        if meta is not None:
            return meta
        return store_raw(source, url, path.read_bytes(), path)
    owns_client = client is None
    client = client or httpx.Client(timeout=timeout_s, headers={"User-Agent": USER_AGENT}, follow_redirects=True)
    try:
        resp = client.get(url)
        resp.raise_for_status()
        return store_raw(source, url, resp.content, path)
    finally:
        if owns_client:
            client.close()
