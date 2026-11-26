"""Session-aware next-command dataset builder with experience replay."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from nxt.adapters.base import ShellEvent
from nxt.config import DatasetConfig
from nxt.data.store import FeedbackRecord


@dataclass(frozen=True, slots=True)
class TrainingSample:
    """A single prompt -> target next-command supervision example."""

    prompt: str
    completion: str
    cwd: str
    session: str
    timestamp_ns: int
    source: str = "history"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> TrainingSample:
        return cls(
            prompt=str(data["prompt"]),
            completion=str(data["completion"]),
            cwd=str(data.get("cwd", "")),
            session=str(data.get("session", "")),
            timestamp_ns=int(data.get("timestamp_ns", 0)),
            source=str(data.get("source", "history")),
        )


@dataclass(slots=True)
class DatasetBundle:
    """Train and validation splits ready for fine-tuning or Colab export."""

    train: list[TrainingSample]
    val: list[TrainingSample]

    def write_jsonl(self, output_dir: Path) -> tuple[Path, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        train_path = output_dir / "train.jsonl"
        val_path = output_dir / "val.jsonl"
        _write_samples(train_path, self.train)
        _write_samples(val_path, self.val)
        return train_path, val_path

    @classmethod
    def read_jsonl(cls, dataset_dir: Path) -> DatasetBundle:
        train = _read_samples(dataset_dir / "train.jsonl")
        val = _read_samples(dataset_dir / "val.jsonl")
        return cls(train=train, val=val)


def _write_samples(path: Path, samples: list[TrainingSample]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for sample in samples:
            fh.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")


def _read_samples(path: Path) -> list[TrainingSample]:
    if not path.exists():
        return []
    samples: list[TrainingSample] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            samples.append(TrainingSample.from_dict(json.loads(line)))
    return samples


def format_prompt(
    history: list[ShellEvent],
    *,
    current_cwd: str = "",
    include_cwd: bool = True,
    include_exit_code: bool = True,
) -> str:
    """Format a compact, deterministic prompt for next-command prediction."""
    lines: list[str] = ["<|shell_context|>"]
    if include_cwd and current_cwd:
        lines.append(f"cwd: {current_cwd}")
    if history:
        lines.append("history:")
        for ev in history:
            if include_exit_code:
                lines.append(f"$ {ev.command}  # exit={ev.exit_code}")
            else:
                lines.append(f"$ {ev.command}")
    lines.append("<|next_command|>")
    lines.append("$ ")
    return "\n".join(lines)


def events_to_samples(
    events: list[ShellEvent],
    config: DatasetConfig,
) -> list[TrainingSample]:
    """Group events by shell session and emit sliding-window next-command samples."""
    by_session: dict[str, list[ShellEvent]] = defaultdict(list)
    for ev in events:
        session_key = ev.session or "__default__"
        by_session[session_key].append(ev)

    samples: list[TrainingSample] = []
    for session_key, session_events in by_session.items():
        ordered = sorted(session_events, key=lambda e: (e.timestamp_ns, e.id))
        for idx in range(1, len(ordered)):
            target = ordered[idx]
            start = max(0, idx - config.context_window)
            ctx = ordered[start:idx]
            prompt = format_prompt(
                ctx,
                current_cwd=target.cwd,
                include_cwd=config.include_cwd,
                include_exit_code=config.include_exit_code,
            )
            samples.append(
                TrainingSample(
                    prompt=prompt,
                    completion=target.command,
                    cwd=target.cwd,
                    session=session_key,
                    timestamp_ns=target.timestamp_ns,
                    source="history",
                )
            )

    samples.sort(key=lambda s: s.timestamp_ns)
    return samples


def feedback_to_samples(feedback: list[FeedbackRecord]) -> list[TrainingSample]:
    """Convert explicit user feedback into high-signal correction/confirmation samples."""
    samples: list[TrainingSample] = []
    for rec in feedback:
        target = rec.actual_command.strip()
        if not target:
            continue
        samples.append(
            TrainingSample(
                prompt=rec.prompt,
                completion=target,
                cwd="",
                session="feedback",
                timestamp_ns=rec.timestamp_ns,
                source="feedback_accepted" if rec.accepted else "feedback_corrected",
            )
        )
    return samples


def build_dataset(
    all_events: list[ShellEvent],
    config: DatasetConfig,
    *,
    new_since_timestamp_ns: int | None = None,
    feedback: list[FeedbackRecord] | None = None,
) -> DatasetBundle:
    """Build train/val splits with chronological validation and experience replay.

    When `new_since_timestamp_ns` is provided (continual learning mode):
    - New samples (timestamp > watermark) are always included.
    - Historical samples are sampled according to `config.replay_ratio` and
      `config.max_replay_samples` to prevent catastrophic forgetting.
    - Validation is always taken chronologically from the tail so evaluation
      reflects future-command generalization.
    """
    all_samples = events_to_samples(all_events, config)
    fb_samples = feedback_to_samples(feedback or [])

    if new_since_timestamp_ns is not None:
        new_samples = [s for s in all_samples if s.timestamp_ns > new_since_timestamp_ns]
        old_samples = [s for s in all_samples if s.timestamp_ns <= new_since_timestamp_ns]

        rng = random.Random(config.seed)
        target_replay = 0
        if new_samples and config.replay_ratio > 0 and old_samples:
            desired = int(
                round(len(new_samples) * config.replay_ratio / max(1e-6, 1.0 - config.replay_ratio))
            )
            target_replay = min(len(old_samples), config.max_replay_samples, max(1, desired))

        replay_samples = rng.sample(old_samples, target_replay) if target_replay > 0 else []
        combined = sorted(replay_samples + new_samples + fb_samples, key=lambda s: s.timestamp_ns)
    else:
        combined = sorted(all_samples + fb_samples, key=lambda s: s.timestamp_ns)

    if not combined:
        return DatasetBundle(train=[], val=[])

    if config.val_split <= 0.0 or len(combined) < 5:
        return DatasetBundle(train=combined, val=[])

    val_count = max(1, int(round(len(combined) * config.val_split)))
    train_samples = combined[:-val_count]
    val_samples = combined[-val_count:]
    return DatasetBundle(train=train_samples, val=val_samples)
