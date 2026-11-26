"""Bash history adapter (~/.bash_history) supporting plain and timestamped formats."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from nxt.adapters.base import ShellEvent


class BashHistoryAdapter:
    """Reads shell commands from ~/.bash_history (both plain and HISTTIMEFORMAT `#ts`)."""

    name: str = "bash"

    def __init__(
        self,
        history_path: Path | None = None,
        *,
        min_command_length: int = 2,
        max_command_length: int = 512,
    ) -> None:
        if history_path is not None:
            self.history_path = history_path.expanduser()
        else:
            env_hist = os.environ.get("HISTFILE")
            self.history_path = (
                Path(env_hist).expanduser() if env_hist else Path.home() / ".bash_history"
            )
        self.min_command_length = min_command_length
        self.max_command_length = max_command_length

    def is_available(self) -> bool:
        return self.history_path.exists() and self.history_path.is_file()

    def fetch_since(
        self,
        since_timestamp_ns: int | None = None,
        limit: int | None = None,
    ) -> list[ShellEvent]:
        if not self.is_available():
            raise FileNotFoundError(f"Bash history file not found at {self.history_path}")

        raw_lines = self.history_path.read_text(encoding="utf-8", errors="replace").splitlines()
        events: list[ShellEvent] = []
        pending_ts_ns: int | None = None
        seq_idx = 0

        for line in raw_lines:
            stripped = line.strip()
            if not stripped:
                continue

            # Extended bash history timestamp line: `#1700000000`
            if stripped.startswith("#") and stripped[1:].isdigit() and len(stripped) >= 10:
                pending_ts_ns = int(stripped[1:]) * 1_000_000_000
                continue

            seq_idx += 1
            if pending_ts_ns is not None:
                ts_ns = pending_ts_ns + seq_idx
                pending_ts_ns = None
            else:
                ts_ns = seq_idx * 1_000_000

            if since_timestamp_ns is not None and ts_ns <= since_timestamp_ns:
                continue

            if len(stripped) < self.min_command_length or len(stripped) > self.max_command_length:
                continue

            digest = hashlib.sha1(f"{seq_idx}:{stripped}".encode()).hexdigest()[:16]
            events.append(
                ShellEvent(
                    id=f"bash-{digest}",
                    command=stripped,
                    cwd="",
                    exit_code=0,
                    timestamp_ns=ts_ns,
                    session="bash",
                    source=self.name,
                )
            )
            if limit is not None and len(events) >= limit:
                break

        return events
