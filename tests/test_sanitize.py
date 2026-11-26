"""Tests for command secret redaction and privacy sanitization."""

from __future__ import annotations

from nxt.adapters.base import ShellEvent
from nxt.config import SanitizeConfig
from nxt.data.sanitize import CommandSanitizer


def _ev(cmd: str, cwd: str = "/home/ryu/Projects/nxt") -> ShellEvent:
    return ShellEvent(id="1", command=cmd, cwd=cwd, exit_code=0, timestamp_ns=100)


def test_redacts_common_secrets_and_home_paths() -> None:
    sanitizer = CommandSanitizer(SanitizeConfig())

    ev = _ev(
        "curl -H 'Authorization: Bearer mySuperSecretToken12345' "
        "https://user:topsecret@api.example.com/v1 /home/ryu/data.json"
    )
    cleaned = sanitizer.sanitize_event(ev)
    assert cleaned is not None
    assert "mySuperSecretToken12345" not in cleaned.command
    assert "topsecret" not in cleaned.command
    assert "/home/ryu" not in cleaned.command
    assert "~/data.json" in cleaned.command
    assert cleaned.cwd == "~/Projects/nxt"


def test_redacts_env_and_cli_flag_secrets() -> None:
    sanitizer = CommandSanitizer(SanitizeConfig())

    text1, had1 = sanitizer.sanitize_text(
        "OPENAI_API_KEY=sk-proj-1234567890abcdefghij python app.py"
    )
    assert had1
    assert "1234567890" not in text1

    text2, had2 = sanitizer.sanitize_text("mysql -u root --password=hunter2 mydb")
    assert had2
    assert "hunter2" not in text2


def test_ignores_sensitive_prefixes_and_drop_on_secret() -> None:
    sanitizer = CommandSanitizer(SanitizeConfig(drop_on_secret=True))

    assert sanitizer.sanitize_event(_ev("export API_KEY=123")) is None
    assert sanitizer.sanitize_event(_ev("passwd")) is None
    assert sanitizer.sanitize_event(_ev("echo ghp_1234567890abcdefghijklmnop")) is None
    assert sanitizer.sanitize_event(_ev("git status")) is not None
