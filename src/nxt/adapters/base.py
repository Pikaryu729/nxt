"""Base protocol and canonical event schema for shell history adapters."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class ShellEvent:
    """A single normalized shell command execution event."""

    id: str
    command: str
    cwd: str
    exit_code: int
    timestamp_ns: int
    duration_ns: int = 0
    session: str = ""
    hostname: str = ""
    source: str = "atuin"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ShellEvent:
        return cls(
            id=str(data["id"]),
            command=str(data["command"]),
            cwd=str(data.get("cwd", "")),
            exit_code=int(data.get("exit_code", 0)),
            timestamp_ns=int(data["timestamp_ns"]),
            duration_ns=int(data.get("duration_ns", 0)),
            session=str(data.get("session", "")),
            hostname=str(data.get("hostname", "")),
            source=str(data.get("source", "atuin")),
        )


class HistoryAdapter(Protocol):
    """Protocol implemented by all shell history sources (Atuin, zsh, fish, etc.)."""

    name: str

    def is_available(self) -> bool:
        """Return True if the underlying history source can be read."""
        ...

    def fetch_since(
        self,
        since_timestamp_ns: int | None = None,
        limit: int | None = None,
    ) -> list[ShellEvent]:
        """Fetch events strictly newer than `since_timestamp_ns`, ordered oldest-first."""
        ...
