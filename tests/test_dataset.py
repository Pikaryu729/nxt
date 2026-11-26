"""Tests for session-based dataset construction and experience replay."""

from __future__ import annotations

from pathlib import Path

from nxt.adapters.base import ShellEvent
from nxt.config import DatasetConfig
from nxt.data.dataset import DatasetBundle, build_dataset
from nxt.data.store import FeedbackRecord


def _make_events(n: int, session: str = "s1", start_ts: int = 100) -> list[ShellEvent]:
    return [
        ShellEvent(
            id=f"{session}-{i}",
            command=f"cmd_{i}",
            cwd="~/repo",
            exit_code=0,
            timestamp_ns=start_ts + i * 10,
            session=session,
        )
        for i in range(n)
    ]


def test_dataset_builds_sliding_windows_and_chronological_val(tmp_path: Path) -> None:
    events = _make_events(12, session="s1")
    cfg = DatasetConfig(context_window=3, val_split=0.2, seed=42)
    bundle = build_dataset(events, cfg)

    # 12 events in one session produce 11 next-command samples
    assert len(bundle.train) + len(bundle.val) == 11
    assert len(bundle.val) == 2
    assert bundle.train[-1].timestamp_ns < bundle.val[0].timestamp_ns
    assert "$ cmd_0" in bundle.train[0].prompt
    assert bundle.train[0].completion == "cmd_1"

    # Round-trip JSONL
    bundle.write_jsonl(tmp_path)
    reloaded = DatasetBundle.read_jsonl(tmp_path)
    assert len(reloaded.train) == len(bundle.train)
    assert len(reloaded.val) == len(bundle.val)


def test_experience_replay_mixes_old_and_new_plus_feedback() -> None:
    old_events = _make_events(20, session="old", start_ts=100)
    new_events = _make_events(10, session="new", start_ts=1000)
    watermark = old_events[-1].timestamp_ns

    fb = [
        FeedbackRecord(
            prompt="<|shell_context|>\n$ git status\n<|next_command|>\n$ ",
            predicted_command="git push",
            actual_command="git add .",
            accepted=False,
            timestamp_ns=2000,
        )
    ]

    cfg = DatasetConfig(context_window=3, val_split=0.1, replay_ratio=0.4, seed=7)
    bundle = build_dataset(
        old_events + new_events,
        cfg,
        new_since_timestamp_ns=watermark,
        feedback=fb,
    )
    all_samples = bundle.train + bundle.val
    sources = {s.source for s in all_samples}
    assert "feedback_corrected" in sources
    # Should include all 9 new session samples + some replayed old samples + 1 feedback sample
    assert any(s.timestamp_ns <= watermark for s in all_samples)
    assert sum(1 for s in all_samples if s.session == "new") == 9
