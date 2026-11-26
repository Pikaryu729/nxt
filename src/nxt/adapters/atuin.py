"""Atuin shell history adapter (read-only SQLite + CLI fallback)."""

from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import tempfile
import tomllib
from pathlib import Path

from nxt.adapters.base import ShellEvent


def discover_atuin_db_path(explicit_path: Path | None = None) -> Path:
    """Resolve the Atuin SQLite history database path.

    Resolution order:
    1. Explicit path argument
    2. ATUIN_DB_PATH environment variable
    3. `db_path` inside ~/.config/atuin/config.toml (or $XDG_CONFIG_HOME/atuin/config.toml)
    4. Default $XDG_DATA_HOME/atuin/history.db or ~/.local/share/atuin/history.db
    """
    if explicit_path is not None:
        return explicit_path.expanduser()

    env_path = os.environ.get("ATUIN_DB_PATH")
    if env_path:
        return Path(env_path).expanduser()

    xdg_config = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    config_file = xdg_config / "atuin" / "config.toml"
    if config_file.exists():
        try:
            with config_file.open("rb") as fh:
                cfg = tomllib.load(fh)
            if isinstance(cfg.get("db_path"), str) and cfg["db_path"].strip():
                return Path(cfg["db_path"]).expanduser()
        except Exception:
            pass

    xdg_data = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return xdg_data / "atuin" / "history.db"


class AtuinAdapter:
    """Reads shell command history incrementally from Atuin's SQLite database.

    Opens the database strictly read-only so it never interferes with a live
    shell session writing to Atuin. If the DB is locked, falls back to reading
    from a temporary snapshot copy.
    """

    name: str = "atuin"

    def __init__(
        self,
        db_path: Path | None = None,
        *,
        include_failed: bool = False,
        min_command_length: int = 2,
        max_command_length: int = 512,
    ) -> None:
        self.db_path = discover_atuin_db_path(db_path)
        self.include_failed = include_failed
        self.min_command_length = min_command_length
        self.max_command_length = max_command_length

    def is_available(self) -> bool:
        return self.db_path.exists() and self.db_path.is_file()

    def fetch_since(
        self,
        since_timestamp_ns: int | None = None,
        limit: int | None = None,
    ) -> list[ShellEvent]:
        """Fetch Atuin history rows newer than `since_timestamp_ns` (oldest first)."""
        if not self.is_available():
            raise FileNotFoundError(
                f"Atuin database not found at {self.db_path}. "
                "Set `atuin.db_path` in config or ATUIN_DB_PATH."
            )

        try:
            return self._query_sqlite(self.db_path, since_timestamp_ns, limit)
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc).lower() and "busy" not in str(exc).lower():
                raise
            # Copy DB + WAL/SHM to a temporary directory and query the snapshot
            with tempfile.TemporaryDirectory(prefix="nxt_atuin_") as tmpdir:
                tmp_db = Path(tmpdir) / "history.db"
                shutil.copy2(self.db_path, tmp_db)
                for suffix in ("-wal", "-shm"):
                    sidecar = Path(f"{self.db_path}{suffix}")
                    if sidecar.exists():
                        shutil.copy2(sidecar, Path(f"{tmp_db}{suffix}"))
                return self._query_sqlite(tmp_db, since_timestamp_ns, limit)

    def _query_sqlite(
        self,
        db_file: Path,
        since_timestamp_ns: int | None,
        limit: int | None,
    ) -> list[ShellEvent]:
        uri = f"file:{db_file}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(history)").fetchall()}
            if not columns:
                return []

            where_clauses: list[str] = ["command IS NOT NULL"]
            params: list[object] = []

            if "deleted_at" in columns:
                where_clauses.append("deleted_at IS NULL")

            if since_timestamp_ns is not None:
                where_clauses.append("timestamp > ?")
                params.append(int(since_timestamp_ns))

            if not self.include_failed and "exit" in columns:
                where_clauses.append("(exit = 0 OR exit = -1)")

            select_cols = [
                "id",
                "command",
                "cwd" if "cwd" in columns else "'' AS cwd",
                "exit" if "exit" in columns else "0 AS exit",
                "timestamp",
                "duration" if "duration" in columns else "0 AS duration",
                "session" if "session" in columns else "'' AS session",
                "hostname" if "hostname" in columns else "'' AS hostname",
            ]

            sql = (
                f"SELECT {', '.join(select_cols)} FROM history "
                f"WHERE {' AND '.join(where_clauses)} "
                "ORDER BY timestamp ASC, id ASC"
            )
            if limit is not None:
                sql += " LIMIT ?"
                params.append(int(limit))

            rows = conn.execute(sql, params).fetchall()
        finally:
            conn.close()

        events: list[ShellEvent] = []
        for row in rows:
            cmd = str(row["command"]).strip()
            if len(cmd) < self.min_command_length or len(cmd) > self.max_command_length:
                continue
            events.append(
                ShellEvent(
                    id=str(row["id"]),
                    command=cmd,
                    cwd=str(row["cwd"] or ""),
                    exit_code=int(row["exit"]) if row["exit"] is not None else 0,
                    timestamp_ns=int(row["timestamp"]),
                    duration_ns=int(row["duration"]) if row["duration"] is not None else 0,
                    session=str(row["session"] or ""),
                    hostname=str(row["hostname"] or ""),
                    source=self.name,
                )
            )
        return events

    @staticmethod
    def fetch_via_cli(limit: int = 500) -> list[ShellEvent]:
        """Fallback reader using the `atuin` CLI when direct DB access is unavailable."""
        atuin_bin = shutil.which("atuin")
        if not atuin_bin:
            raise FileNotFoundError("`atuin` binary not found in PATH.")

        fmt = "{time}\t{exit}\t{directory}\t{command}"
        proc = subprocess.run(
            [atuin_bin, "search", "--format", fmt, "--limit", str(limit), "--reverse"],
            check=True,
            capture_output=True,
            text=True,
        )
        events: list[ShellEvent] = []
        for idx, line in enumerate(proc.stdout.splitlines()):
            parts = line.split("\t", 3)
            if len(parts) != 4:
                continue
            _, exit_str, cwd, cmd = parts
            cmd = cmd.strip()
            if not cmd:
                continue
            try:
                exit_code = int(exit_str)
            except ValueError:
                exit_code = 0
            events.append(
                ShellEvent(
                    id=f"cli-{idx}",
                    command=cmd,
                    cwd=cwd,
                    exit_code=exit_code,
                    timestamp_ns=idx + 1,
                    source="atuin-cli",
                )
            )
        return events
