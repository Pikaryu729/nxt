"""Tests for BashHistoryAdapter and the statistical Markov + Frecency model."""

from __future__ import annotations

from pathlib import Path

from nxt.adapters.base import ShellEvent
from nxt.adapters.bash import BashHistoryAdapter
from nxt.models.markov import MarkovModel, evaluate_markov


def test_bash_history_adapter_plain_and_timestamped(tmp_path: Path) -> None:
    hist = tmp_path / ".bash_history"
    hist.write_text(
        "#1700000001\n"
        "git status\n"
        "#1700000005\n"
        "git add .\n"
        "x\n"  # too short
        "#1700000010\n"
        "git commit -m 'init'\n",
        encoding="utf-8",
    )
    adapter = BashHistoryAdapter(history_path=hist, min_command_length=2)
    assert adapter.is_available()
    events = adapter.fetch_since()
    assert [e.command for e in events] == ["git status", "git add .", "git commit -m 'init'"]
    assert events[0].timestamp_ns < events[1].timestamp_ns < events[2].timestamp_ns

    # Incremental watermark
    newer = adapter.fetch_since(since_timestamp_ns=events[1].timestamp_ns)
    assert [e.command for e in newer] == ["git commit -m 'init'"]


def test_markov_model_train_predict_save_load_and_eval(tmp_path: Path) -> None:
    events: list[ShellEvent] = []
    ts = 100
    for cycle in range(6):
        for cmd, exit_code in [
            ("git status", 0),
            ("uv run pytest", 1),
            ("git diff", 0),
            ("uv run pytest", 0),
            ("git add .", 0),
            ("git commit -m 'fix'", 0),
        ]:
            ts += 10
            events.append(
                ShellEvent(
                    id=f"e-{ts}",
                    command=cmd,
                    cwd="~/Projects/nxt",
                    exit_code=exit_code,
                    timestamp_ns=ts,
                    session=f"s{cycle}",
                )
            )

    model = MarkovModel().fit(events[:24])
    # After failing pytest, should predict `git diff`
    err_preds = model.predict(cwd="~/Projects/nxt", prev1="uv run pytest", prev_exit=1, k=3)
    assert err_preds[0].command == "git diff"

    # After passing pytest, should predict `git add .`
    ok_preds = model.predict(cwd="~/Projects/nxt", prev1="uv run pytest", prev_exit=0, k=3)
    assert ok_preds[0].command == "git add ."

    # Prefix autocomplete
    pref_preds = model.predict(cwd="~/Projects/nxt", prev1="git add .", prefix="git c", k=1)
    assert pref_preds[0].command == "git commit -m 'fix'"

    # Save & reload round-trip
    model_path = tmp_path / "stat_model.json"
    model.save(model_path)
    reloaded = MarkovModel.load(model_path)
    assert reloaded.predict(cwd="~/Projects/nxt", prev1="git add .", k=1)[0].command == (
        "git commit -m 'fix'"
    )

    # Evaluate on held-out tail
    metrics = evaluate_markov(reloaded, events[24:], online_adapt=True)
    assert metrics.num_samples > 0
    assert metrics.top1_exact >= 0.7
    assert metrics.prefix3_top1_exact >= 0.8
