"""Privacy and secret sanitization for shell command history."""

from __future__ import annotations

import re
from dataclasses import replace

from nxt.adapters.base import ShellEvent
from nxt.config import SanitizeConfig

# Compiled patterns targeting common credentials, tokens, and inline secrets
_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # Cloud & API tokens
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("openai_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b")),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    # Authorization headers & URLs with embedded credentials
    ("bearer_token", re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}")),
    ("url_creds", re.compile(r"(https?://[^/\s:@]+:)([^/\s@]+)(@)")),
    # Inline ENV assignments for secret-looking keys
    (
        "env_secret",
        re.compile(
            r"(?i)\b([A-Z0-9_]*(?:SECRET|TOKEN|PASSWORD|PASSWD|API_KEY|APIKEY|PRIVATE_KEY|AUTH)[A-Z0-9_]*=)"
            r"(['\"]?)([^\s'\";&|]+)\2"
        ),
    ),
    # CLI flags carrying passwords or tokens
    (
        "flag_secret",
        re.compile(
            r"(?i)(--?(?:password|passwd|token|api-key|apikey|secret|auth-token)(?:=|\s+))"
            r"(['\"]?)([^\s'\";&|]+)\2"
        ),
    ),
]

_HOME_PATH_PATTERN = re.compile(r"(?:/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+)")


class CommandSanitizer:
    """Redacts secrets and normalizes paths before commands enter training data."""

    def __init__(self, config: SanitizeConfig | None = None) -> None:
        self.config = config or SanitizeConfig()

    def sanitize_text(self, text: str) -> tuple[str, bool]:
        """Return `(sanitized_text, had_secret)`."""
        result = text
        had_secret = False

        if self.config.redact_secrets:
            for name, pattern in _SECRET_PATTERNS:
                if name == "bearer_token":
                    new_res, count = pattern.subn(r"\1<REDACTED>", result)
                elif name == "url_creds":
                    new_res, count = pattern.subn(r"\1<REDACTED>\3", result)
                elif name in ("env_secret", "flag_secret"):
                    new_res, count = pattern.subn(r"\1\2<REDACTED>\2", result)
                else:
                    new_res, count = pattern.subn("<REDACTED>", result)
                if count > 0:
                    had_secret = True
                    result = new_res

        if self.config.redact_home_paths:
            result = _HOME_PATH_PATTERN.sub("~", result)

        return result, had_secret

    def sanitize_event(self, event: ShellEvent) -> ShellEvent | None:
        """Sanitize a ShellEvent, or return None if it should be dropped."""
        stripped = event.command.strip()
        if not stripped:
            return None

        lowered = stripped.lower()
        for prefix in self.config.ignored_prefixes:
            if lowered.startswith(prefix.lower()):
                return None

        clean_cmd, had_secret = self.sanitize_text(stripped)
        if had_secret and self.config.drop_on_secret:
            return None

        clean_cwd = event.cwd
        if self.config.redact_home_paths and clean_cwd:
            clean_cwd = _HOME_PATH_PATTERN.sub("~", clean_cwd)

        return replace(event, command=clean_cmd, cwd=clean_cwd)

    def sanitize_batch(self, events: list[ShellEvent]) -> tuple[list[ShellEvent], int]:
        """Sanitize a batch of events, returning `(kept_events, dropped_count)`."""
        kept: list[ShellEvent] = []
        dropped = 0
        for ev in events:
            cleaned = self.sanitize_event(ev)
            if cleaned is None:
                dropped += 1
            else:
                kept.append(cleaned)
        return kept, dropped
