"""Tests for AtuinAdapter against a realistic Atuin SQLite history schema."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from nxt.adapters.atuin import AtuinAdapter


def _create_mock_atuin_db(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE history (
            id TEXT PRIMARY KEY,
            timestamp INTEGER NOT NULL,
            duration INTEGER NOT NULL,
            exit INTEGER NOT NULL,
            command TEXT NOT NULL,
            cwd TEXT NOT NULL,
            session TEXT NOT NULL,
            hostname TEXT NOT NULL,
            deleted_at INTEGER
        );
        """
    )
    rows = [
        ("1", 1000, 10, 0, "git status", "/home/ryu/app", "s1", "host", None),
        ("2", 2000, 15, 1, "git push origin bad", "/home/ryu/app", "s1", "host", None),
        ("3", 3000, 20, 0, "git add .", "/home/ryu/app", "s1", "host", None),
        ("4", 4000, 5, 0, "rm -rf secret", "/home/ryu/app", "s1", "host", 9999),
        ("5", 5000, 12, 0, "x", "/home/ryu/app", "s1", "host", None),  # too short
        ("6", 6000, 30, 0, "pytest -q", "/home/ryu/app", "s1", "host", None),
    ]
    conn.executemany(
        "INSERT INTO history VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()
    conn.close()


def test_atuin_adapter_filters_and_watermarks(tmp_path: Path) -> None:
    db_path = tmp_path / "history.db"
    _create_mock_atuin_db(db_path)

    adapter = AtuinAdapter(db_path=db_path, include_failed=False, min_command_length=2)
    assert adapter.is_available()

    events = adapter.fetch_since()
    assert [e.id for e in events] == ["1", "3", "6"]
    assert [e.command for e in events] == ["git status", "git add .", "pytest -q"]

    # Incremental fetch strictly after timestamp 3000
    newer = adapter.fetch_since(since_timestamp_ns=3000)
    assert [e.id for e in newer] == ["6"]


def test_atuin_adapter_include_failed(tmp_path: Path) -> None:
    db_path = tmp_path / "history.db"
    _create_mock_atuin_db(db_path)

    adapter = AtuinAdapter(db_path=db_path, include_failed=True, min_command_length=2)
    events = adapter.fetch_since()
    assert [e.id for e in events] == ["1", "2", "3", "6"]
