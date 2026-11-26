"""Local SQLite store for sanitized shell events, feedback, and ingestion watermarks."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from nxt.adapters.base import ShellEvent


@dataclass(frozen=True, slots=True)
class FeedbackRecord:
    """Explicit or implicit feedback on a model prediction."""

    prompt: str
    predicted_command: str
    actual_command: str
    accepted: bool
    timestamp_ns: int
    adapter_version: str = ""


class EventStore:
    """Persistent local store for sanitized events, watermarks, and user feedback."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id TEXT PRIMARY KEY,
                    command TEXT NOT NULL,
                    cwd TEXT NOT NULL DEFAULT '',
                    exit_code INTEGER NOT NULL DEFAULT 0,
                    timestamp_ns INTEGER NOT NULL,
                    duration_ns INTEGER NOT NULL DEFAULT 0,
                    session TEXT NOT NULL DEFAULT '',
                    hostname TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL DEFAULT 'atuin',
                    ingested_at_ns INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_events_ts ON events(timestamp_ns);
                CREATE INDEX IF NOT EXISTS idx_events_session_ts ON events(session, timestamp_ns);

                CREATE TABLE IF NOT EXISTS watermarks (
                    source TEXT PRIMARY KEY,
                    last_timestamp_ns INTEGER NOT NULL,
                    updated_at_ns INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prompt TEXT NOT NULL,
                    predicted_command TEXT NOT NULL,
                    actual_command TEXT NOT NULL,
                    accepted INTEGER NOT NULL,
                    adapter_version TEXT NOT NULL DEFAULT '',
                    timestamp_ns INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_feedback_ts ON feedback(timestamp_ns);

                CREATE TABLE IF NOT EXISTS training_runs (
                    run_id TEXT PRIMARY KEY,
                    last_trained_event_ts_ns INTEGER NOT NULL,
                    num_events INTEGER NOT NULL,
                    adapter_version TEXT NOT NULL,
                    promoted INTEGER NOT NULL,
                    created_at_ns INTEGER NOT NULL
                );
                """
            )

    def get_watermark(self, source: str) -> int | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT last_timestamp_ns FROM watermarks WHERE source = ?",
                (source,),
            ).fetchone()
        return int(row["last_timestamp_ns"]) if row is not None else None

    def set_watermark(self, source: str, timestamp_ns: int) -> None:
        now_ns = time.time_ns()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO watermarks (source, last_timestamp_ns, updated_at_ns)
                VALUES (?, ?, ?)
                ON CONFLICT(source) DO UPDATE SET
                    last_timestamp_ns = MAX(
                        watermarks.last_timestamp_ns, excluded.last_timestamp_ns
                    ),
                    updated_at_ns = excluded.updated_at_ns
                """,
                (source, int(timestamp_ns), now_ns),
            )

    def upsert_events(self, events: list[ShellEvent]) -> int:
        """Insert new events, ignoring duplicates by ID. Returns count of newly inserted rows."""
        if not events:
            return 0
        now_ns = time.time_ns()
        inserted = 0
        with self._connect() as conn:
            for ev in events:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO events (
                        id, command, cwd, exit_code, timestamp_ns,
                        duration_ns, session, hostname, source, ingested_at_ns
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ev.id,
                        ev.command,
                        ev.cwd,
                        ev.exit_code,
                        ev.timestamp_ns,
                        ev.duration_ns,
                        ev.session,
                        ev.hostname,
                        ev.source,
                        now_ns,
                    ),
                )
                inserted += cur.rowcount
        return inserted

    def list_events(
        self,
        *,
        since_timestamp_ns: int | None = None,
        until_timestamp_ns: int | None = None,
        limit: int | None = None,
    ) -> list[ShellEvent]:
        clauses: list[str] = []
        params: list[object] = []
        if since_timestamp_ns is not None:
            clauses.append("timestamp_ns > ?")
            params.append(int(since_timestamp_ns))
        if until_timestamp_ns is not None:
            clauses.append("timestamp_ns <= ?")
            params.append(int(until_timestamp_ns))

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM events {where} ORDER BY timestamp_ns ASC, id ASC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(int(limit))

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        return [
            ShellEvent(
                id=str(r["id"]),
                command=str(r["command"]),
                cwd=str(r["cwd"]),
                exit_code=int(r["exit_code"]),
                timestamp_ns=int(r["timestamp_ns"]),
                duration_ns=int(r["duration_ns"]),
                session=str(r["session"]),
                hostname=str(r["hostname"]),
                source=str(r["source"]),
            )
            for r in rows
        ]

    def count_events(self, since_timestamp_ns: int | None = None) -> int:
        with self._connect() as conn:
            if since_timestamp_ns is None:
                row = conn.execute("SELECT COUNT(*) AS c FROM events").fetchone()
            else:
                row = conn.execute(
                    "SELECT COUNT(*) AS c FROM events WHERE timestamp_ns > ?",
                    (int(since_timestamp_ns),),
                ).fetchone()
        return int(row["c"]) if row is not None else 0

    def add_feedback(self, record: FeedbackRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO feedback (
                    prompt, predicted_command, actual_command,
                    accepted, adapter_version, timestamp_ns
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    record.prompt,
                    record.predicted_command,
                    record.actual_command,
                    1 if record.accepted else 0,
                    record.adapter_version,
                    record.timestamp_ns,
                ),
            )

    def list_feedback(self, since_timestamp_ns: int | None = None) -> list[FeedbackRecord]:
        with self._connect() as conn:
            if since_timestamp_ns is None:
                rows = conn.execute("SELECT * FROM feedback ORDER BY timestamp_ns ASC").fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM feedback WHERE timestamp_ns > ? ORDER BY timestamp_ns ASC",
                    (int(since_timestamp_ns),),
                ).fetchall()
        return [
            FeedbackRecord(
                prompt=str(r["prompt"]),
                predicted_command=str(r["predicted_command"]),
                actual_command=str(r["actual_command"]),
                accepted=bool(r["accepted"]),
                adapter_version=str(r["adapter_version"]),
                timestamp_ns=int(r["timestamp_ns"]),
            )
            for r in rows
        ]

    def get_last_trained_timestamp(self) -> int | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT MAX(last_trained_event_ts_ns) AS ts FROM training_runs"
            ).fetchone()
        if row is None or row["ts"] is None:
            return None
        return int(row["ts"])

    def record_training_run(
        self,
        *,
        run_id: str,
        last_trained_event_ts_ns: int,
        num_events: int,
        adapter_version: str,
        promoted: bool,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO training_runs (
                    run_id, last_trained_event_ts_ns, num_events,
                    adapter_version, promoted, created_at_ns
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    int(last_trained_event_ts_ns),
                    int(num_events),
                    adapter_version,
                    1 if promoted else 0,
                    time.time_ns(),
                ),
            )
