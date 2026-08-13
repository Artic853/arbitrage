"""Real visitor / feature-use counter.

Counts are genuine: one row per visit, deduped per (visitor, UTC day) for the
unique figure. Nothing here seeds, offsets, or estimates a number.

Mount it on any FastAPI app::

    from .usage import router as usage_router
    app.include_router(usage_router)

Storage is SQLite at ``$USAGE_DB`` (default ``./usage.db``). On a host with an
ephemeral filesystem the file is lost on redeploy and the count restarts from
zero -- document that rather than papering over it.
"""

from __future__ import annotations

import os
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter
from pydantic import BaseModel, Field

DB_PATH = os.environ.get("USAGE_DB", "usage.db")

_lock = threading.Lock()
_conn: Optional[sqlite3.Connection] = None


def _db() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        _conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        _conn.execute("PRAGMA journal_mode=WAL")
        _conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS visits (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                visitor_id TEXT NOT NULL,
                day        TEXT NOT NULL,
                ts         TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_visits_visitor ON visits(visitor_id);
            CREATE UNIQUE INDEX IF NOT EXISTS idx_visits_visitor_day
                ON visits(visitor_id, day);

            CREATE TABLE IF NOT EXISTS events (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                name       TEXT NOT NULL,
                visitor_id TEXT,
                ts         TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_events_name ON events(name);

            CREATE TABLE IF NOT EXISTS meta (
                key   TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )
        _conn.execute(
            "INSERT OR IGNORE INTO meta(key, value) VALUES ('since', ?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"),),
        )
        _conn.commit()
    return _conn


def _now():
    now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%d"), now.isoformat(timespec="seconds")


router = APIRouter(prefix="/api/usage", tags=["usage"])


class VisitIn(BaseModel):
    visitor_id: str = Field(min_length=1, max_length=64)


class EventIn(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    visitor_id: Optional[str] = Field(default=None, max_length=64)


def _stats(conn: sqlite3.Connection) -> dict:
    unique = conn.execute(
        "SELECT COUNT(DISTINCT visitor_id) FROM visits"
    ).fetchone()[0]
    total = conn.execute("SELECT COUNT(*) FROM visits").fetchone()[0]
    since = conn.execute(
        "SELECT value FROM meta WHERE key = 'since'"
    ).fetchone()[0]
    events = {
        name: count
        for name, count in conn.execute(
            "SELECT name, COUNT(*) FROM events GROUP BY name ORDER BY 2 DESC"
        )
    }
    return {
        "unique_visitors": unique,
        "total_visits": total,
        "since": since,
        "events": events,
    }


@router.get("")
@router.get("/")
def get_usage() -> dict:
    with _lock:
        return _stats(_db())


@router.post("/visit")
def record_visit(payload: VisitIn) -> dict:
    day, ts = _now()
    with _lock:
        conn = _db()
        # Unique index on (visitor_id, day) makes a repeat visit the same day a
        # no-op for the unique count while still being an honest single row.
        conn.execute(
            "INSERT OR IGNORE INTO visits(visitor_id, day, ts) VALUES (?, ?, ?)",
            (payload.visitor_id, day, ts),
        )
        conn.commit()
        return _stats(conn)


@router.post("/event")
def record_event(payload: EventIn) -> dict:
    _, ts = _now()
    with _lock:
        conn = _db()
        conn.execute(
            "INSERT INTO events(name, visitor_id, ts) VALUES (?, ?, ?)",
            (payload.name, payload.visitor_id, ts),
        )
        conn.commit()
        return _stats(conn)
