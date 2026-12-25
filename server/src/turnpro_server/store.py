"""SQLite job store (jobs.db under TURNPRO_WORK_DIR).

One connection, guarded by a lock, shared by the event loop and runner
threads. State transitions are single conditional UPDATEs so a cancel and a
worker claim cannot both win.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_CROCKFORD = "0123456789abcdefghjkmnpqrstvwxyz"
JOB_ID_RE = re.compile(r"^job_[0-9a-hjkmnp-tv-z]{26}$")


def new_job_id() -> str:
    """ULID-style id: 48-bit millisecond time + 80 random bits, base32."""
    value = (int(time.time() * 1000) << 80) | secrets.randbits(80)
    chars = []
    for _ in range(26):
        chars.append(_CROCKFORD[value & 31])
        value >>= 5
    return "job_" + "".join(reversed(chars))


def is_valid_job_id(job_id: str) -> bool:
    return bool(JOB_ID_RE.fullmatch(job_id))


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class JobRecord:
    job_id: str
    clip_id: str | None
    status: str
    stage: str
    progress: float
    created_at: str
    started_at: str | None
    finished_at: str | None
    error: str | None
    provenance: dict[str, str] | None
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    inputs: dict[str, str] = field(default_factory=dict)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id       TEXT PRIMARY KEY,
    clip_id      TEXT,
    status       TEXT NOT NULL,
    stage        TEXT NOT NULL,
    progress     REAL NOT NULL DEFAULT 0,
    created_at   TEXT NOT NULL,
    started_at   TEXT,
    finished_at  TEXT,
    error        TEXT,
    provenance   TEXT,
    artifacts    TEXT NOT NULL DEFAULT '[]',
    metadata     TEXT NOT NULL DEFAULT '{}',
    inputs       TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status);
"""

_COLUMNS = (
    "job_id, clip_id, status, stage, progress, created_at, started_at, "
    "finished_at, error, provenance, artifacts, metadata, inputs"
)


class JobStore:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            str(db_path), check_same_thread=False, isolation_level=None
        )
        try:
            os.chmod(db_path, 0o600)
        except OSError:
            pass
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # -- reads -------------------------------------------------------------

    @staticmethod
    def _row(row: tuple) -> JobRecord:
        return JobRecord(
            job_id=row[0],
            clip_id=row[1],
            status=row[2],
            stage=row[3],
            progress=float(row[4]),
            created_at=row[5],
            started_at=row[6],
            finished_at=row[7],
            error=row[8],
            provenance=json.loads(row[9]) if row[9] else None,
            artifacts=json.loads(row[10]),
            metadata=json.loads(row[11]),
            inputs=json.loads(row[12]),
        )

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            row = self._conn.execute(
                f"SELECT {_COLUMNS} FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        return self._row(row) if row else None

    def ids_with_status(self, *statuses: str) -> list[str]:
        marks = ",".join("?" * len(statuses))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT job_id FROM jobs WHERE status IN ({marks}) ORDER BY created_at, job_id",
                statuses,
            ).fetchall()
        return [r[0] for r in rows]

    def count_status(self, *statuses: str) -> int:
        marks = ",".join("?" * len(statuses))
        with self._lock:
            return self._conn.execute(
                f"SELECT COUNT(*) FROM jobs WHERE status IN ({marks})", statuses
            ).fetchone()[0]

    def terminal_finished_before(self, cutoff_iso: str) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT job_id FROM jobs WHERE status IN ('succeeded','failed','cancelled') "
                "AND COALESCE(finished_at, created_at) < ?",
                (cutoff_iso,),
            ).fetchall()
        return [r[0] for r in rows]

    # -- writes ------------------------------------------------------------

    def create(
        self,
        job_id: str,
        clip_id: str | None,
        metadata: dict[str, Any],
        inputs: dict[str, str],
    ) -> JobRecord:
        now = utc_now()
        with self._lock:
            self._conn.execute(
                "INSERT INTO jobs (job_id, clip_id, status, stage, progress, created_at, "
                "metadata, inputs) VALUES (?, ?, 'queued', 'queued', 0, ?, ?, ?)",
                (job_id, clip_id, now, json.dumps(metadata), json.dumps(inputs)),
            )
        record = self.get(job_id)
        assert record is not None
        return record

    def claim(self, job_id: str) -> bool:
        """queued -> running. False if the job was cancelled or removed first."""
        with self._lock:
            cur = self._conn.execute(
                "UPDATE jobs SET status='running', stage='starting', started_at=? "
                "WHERE job_id=? AND status='queued'",
                (utc_now(), job_id),
            )
        return cur.rowcount == 1

    def set_progress(self, job_id: str, stage: str, progress: float) -> None:
        progress = min(max(float(progress), 0.0), 1.0)
        with self._lock:
            # Progress never moves backwards and only applies to running jobs.
            self._conn.execute(
                "UPDATE jobs SET stage=?, progress=MAX(progress, ?) "
                "WHERE job_id=? AND status='running'",
                (stage[:64], progress, job_id),
            )

    def succeed(
        self, job_id: str, provenance: dict[str, str], artifacts: list[dict[str, Any]]
    ) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE jobs SET status='succeeded', stage='complete', progress=1.0, "
                "finished_at=?, error=NULL, provenance=?, artifacts=? "
                "WHERE job_id=? AND status='running'",
                (utc_now(), json.dumps(provenance), json.dumps(artifacts), job_id),
            )
        return cur.rowcount == 1

    def fail(self, job_id: str, error: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE jobs SET status='failed', stage='failed', finished_at=?, error=? "
                "WHERE job_id=? AND status IN ('queued','running')",
                (utc_now(), error[:2000], job_id),
            )
        return cur.rowcount == 1

    def cancel(self, job_id: str) -> str | None:
        """Mark an active job cancelled. Returns its previous status if it was
        active, else None. The read and update happen under one lock."""
        with self._lock:
            row = self._conn.execute(
                "SELECT status FROM jobs WHERE job_id=?", (job_id,)
            ).fetchone()
            if not row or row[0] not in ("queued", "running"):
                return None
            self._conn.execute(
                "UPDATE jobs SET status='cancelled', stage='cancelled', finished_at=?, "
                "artifacts='[]' WHERE job_id=?",
                (utc_now(), job_id),
            )
            return row[0]

    def delete(self, job_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM jobs WHERE job_id=?", (job_id,))
        return cur.rowcount == 1

    def fail_interrupted(self) -> list[str]:
        """After a restart, running jobs have no process behind them."""
        ids = self.ids_with_status("running")
        for job_id in ids:
            with self._lock:
                self._conn.execute(
                    "UPDATE jobs SET status='failed', stage='failed', finished_at=?, "
                    "error='server restarted while the job was running' "
                    "WHERE job_id=? AND status='running'",
                    (utc_now(), job_id),
                )
        return ids
