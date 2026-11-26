"""Fast, online-updatable multi-context Markov + Frecency model for shell prediction.

Designed to be trained/evaluated in Python and loaded/updated in <2ms by the Rust
`nxt-client` binary via a compact, versioned JSON format.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from nxt.adapters.base import ShellEvent

MODEL_FORMAT_VERSION = 1


@dataclass(frozen=True, slots=True)
class MarkovWeights:
    """Linear backoff weights across context signals."""

    trigram: float = 0.40
    bigram: float = 0.30
    exit_bigram: float = 0.12
    cwd: float = 0.12
    global_frecency: float = 0.06

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MarkovWeights:
        return cls(
            trigram=float(data.get("trigram", 0.40)),
            bigram=float(data.get("bigram", 0.30)),
            exit_bigram=float(data.get("exit_bigram", 0.12)),
            cwd=float(data.get("cwd", 0.12)),
            global_frecency=float(data.get("global_frecency", 0.06)),
        )


@dataclass(frozen=True, slots=True)
class Prediction:
    command: str
    score: float


@dataclass(frozen=True, slots=True)
class StatEvalMetrics:
    num_samples: int
    top1_exact: float
    top3_exact: float
    top5_exact: float
    mrr_at_5: float
    top1_prefix: float
    prefix3_top1_exact: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def _normalize_cwd(cwd: str) -> str:
    return cwd.strip().rstrip("/") or "~"


def _trigram_key(prev2: str, prev1: str) -> str:
    return f"{prev2}\t{prev1}"


def _exit_key(prev1: str, exit_code: int) -> str:
    status = "err" if exit_code != 0 else "ok"
    return f"{prev1}\t{status}"


class MarkovModel:
    """Recency-weighted backoff Markov + directory frecency model."""

    def __init__(
        self,
        *,
        weights: MarkovWeights | None = None,
        decay: float = 0.9995,
        max_per_context: int = 25,
        max_global: int = 5000,
    ) -> None:
        self.weights = weights or MarkovWeights()
        self.decay = decay
        self.max_per_context = max_per_context
        self.max_global = max_global

        self.global_counts: dict[str, float] = {}
        self.bigram_counts: dict[str, dict[str, float]] = {}
        self.trigram_counts: dict[str, dict[str, float]] = {}
        self.exit_counts: dict[str, dict[str, float]] = {}
        self.cwd_counts: dict[str, dict[str, float]] = {}
        self.total_events: int = 0

    def fit(self, events: list[ShellEvent]) -> MarkovModel:
        """Train from a chronologically ordered list of ShellEvents."""
        by_session: dict[str, list[ShellEvent]] = defaultdict(list)
        for ev in events:
            by_session[ev.session or "__default__"].append(ev)

        # Compute recency weight across the full ordered timeline
        ordered_all = sorted(events, key=lambda e: (e.timestamp_ns, e.id))
        n = len(ordered_all)
        if n == 0:
            return self

        rank_by_id = {ev.id: idx for idx, ev in enumerate(ordered_all)}

        for session_events in by_session.values():
            ordered = sorted(session_events, key=lambda e: (e.timestamp_ns, e.id))
            prev2 = ""
            prev1 = ""
            prev_exit = 0
            for ev in ordered:
                age = (n - 1) - rank_by_id.get(ev.id, n - 1)
                weight = math.pow(self.decay, age)
                self.update(
                    command=ev.command,
                    cwd=ev.cwd,
                    prev1=prev1,
                    prev2=prev2,
                    prev_exit=prev_exit,
                    weight=weight,
                )
                prev2 = prev1
                prev1 = ev.command
                prev_exit = ev.exit_code

        self.prune()
        return self

    def update(
        self,
        *,
        command: str,
        cwd: str = "",
        prev1: str = "",
        prev2: str = "",
        prev_exit: int = 0,
        weight: float = 1.0,
    ) -> None:
        """Online single-event update (O(1))."""
        cmd = command.strip()
        if not cmd:
            return

        self.total_events += 1
        self.global_counts[cmd] = self.global_counts.get(cmd, 0.0) + weight

        if prev1:
            bucket = self.bigram_counts.setdefault(prev1, {})
            bucket[cmd] = bucket.get(cmd, 0.0) + weight

            ek = _exit_key(prev1, prev_exit)
            ebucket = self.exit_counts.setdefault(ek, {})
            ebucket[cmd] = ebucket.get(cmd, 0.0) + weight

        if prev2 and prev1:
            tk = _trigram_key(prev2, prev1)
            tbucket = self.trigram_counts.setdefault(tk, {})
            tbucket[cmd] = tbucket.get(cmd, 0.0) + weight

        if cwd:
            ncwd = _normalize_cwd(cwd)
            cbucket = self.cwd_counts.setdefault(ncwd, {})
            cbucket[cmd] = cbucket.get(cmd, 0.0) + weight

    def prune(self) -> None:
        """Keep only the top-K entries per context bucket so the model stays compact."""
        self.global_counts = _top_k_dict(self.global_counts, self.max_global)
        for table in (
            self.bigram_counts,
            self.trigram_counts,
            self.exit_counts,
            self.cwd_counts,
        ):
            for key in list(table.keys()):
                table[key] = _top_k_dict(table[key], self.max_per_context)

    def predict(
        self,
        *,
        cwd: str = "",
        prev1: str = "",
        prev2: str = "",
        prev_exit: int = 0,
        prefix: str = "",
        k: int = 5,
    ) -> list[Prediction]:
        """Score and return top-K next-command predictions."""
        scores: dict[str, float] = defaultdict(float)

        def add_table(table: dict[str, float] | None, weight: float) -> None:
            if not table or weight <= 0.0:
                return
            if prefix:
                filtered = {c: v for c, v in table.items() if c.startswith(prefix)}
            else:
                filtered = table
            total = sum(filtered.values())
            if total <= 0.0:
                return
            for cmd, count in filtered.items():
                scores[cmd] += weight * (count / total)

        if prev2 and prev1:
            add_table(self.trigram_counts.get(_trigram_key(prev2, prev1)), self.weights.trigram)
        if prev1:
            add_table(self.bigram_counts.get(prev1), self.weights.bigram)
            add_table(self.exit_counts.get(_exit_key(prev1, prev_exit)), self.weights.exit_bigram)
        if cwd:
            add_table(self.cwd_counts.get(_normalize_cwd(cwd)), self.weights.cwd)
        add_table(self.global_counts, self.weights.global_frecency)

        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [Prediction(command=cmd, score=round(sc, 6)) for cmd, sc in ranked]

    def save(self, path: Path) -> None:
        """Serialize model to compact JSON readable by both Python and Rust `nxt-client`."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": MODEL_FORMAT_VERSION,
            "total_events": self.total_events,
            "decay": self.decay,
            "max_per_context": self.max_per_context,
            "max_global": self.max_global,
            "weights": self.weights.to_dict(),
            "global": _round_dict(self.global_counts),
            "bigram": {k: _round_dict(v) for k, v in self.bigram_counts.items()},
            "trigram": {k: _round_dict(v) for k, v in self.trigram_counts.items()},
            "exit_bigram": {k: _round_dict(v) for k, v in self.exit_counts.items()},
            "cwd": {k: _round_dict(v) for k, v in self.cwd_counts.items()},
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> MarkovModel:
        data = json.loads(path.read_text(encoding="utf-8"))
        model = cls(
            weights=MarkovWeights.from_dict(data.get("weights", {})),
            decay=float(data.get("decay", 0.9995)),
            max_per_context=int(data.get("max_per_context", 25)),
            max_global=int(data.get("max_global", 5000)),
        )
        model.total_events = int(data.get("total_events", 0))
        model.global_counts = {str(k): float(v) for k, v in data.get("global", {}).items()}
        model.bigram_counts = {
            str(k): {str(ck): float(cv) for ck, cv in v.items()}
            for k, v in data.get("bigram", {}).items()
        }
        model.trigram_counts = {
            str(k): {str(ck): float(cv) for ck, cv in v.items()}
            for k, v in data.get("trigram", {}).items()
        }
        model.exit_counts = {
            str(k): {str(ck): float(cv) for ck, cv in v.items()}
            for k, v in data.get("exit_bigram", {}).items()
        }
        model.cwd_counts = {
            str(k): {str(ck): float(cv) for ck, cv in v.items()}
            for k, v in data.get("cwd", {}).items()
        }
        return model


def _top_k_dict(d: dict[str, float], k: int) -> dict[str, float]:
    if len(d) <= k:
        return dict(d)
    return dict(sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))[:k])


def _round_dict(d: dict[str, float]) -> dict[str, float]:
    return {k: round(v, 5) for k, v in d.items()}


def evaluate_markov(
    model: MarkovModel,
    val_events: list[ShellEvent],
    *,
    online_adapt: bool = True,
) -> StatEvalMetrics:
    """Chronologically evaluate the Markov model on held-out events.

    If `online_adapt=True`, each validation event is first predicted (before seeing it)
    and then fed into `model.update()` to measure true continual self-improving accuracy.
    """
    if len(val_events) < 2:
        return StatEvalMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    ordered = sorted(val_events, key=lambda e: (e.timestamp_ns, e.id))
    by_session_prev: dict[str, tuple[str, str, int]] = {}

    total = 0
    top1 = 0
    top3 = 0
    top5 = 0
    mrr_sum = 0.0
    top1_prefix = 0
    prefix3_hits = 0

    for ev in ordered:
        sess = ev.session or "__default__"
        prev2, prev1, prev_exit = by_session_prev.get(sess, ("", "", 0))

        if prev1:
            total += 1
            preds = model.predict(
                cwd=ev.cwd,
                prev1=prev1,
                prev2=prev2,
                prev_exit=prev_exit,
                k=5,
            )
            pred_cmds = [p.command for p in preds]
            target = ev.command.strip()

            if pred_cmds and pred_cmds[0] == target:
                top1 += 1
            if target in pred_cmds[:3]:
                top3 += 1
            if target in pred_cmds[:5]:
                top5 += 1
                rank = pred_cmds.index(target) + 1
                mrr_sum += 1.0 / rank

            if pred_cmds and pred_cmds[0].split(" ")[0] == target.split(" ")[0]:
                top1_prefix += 1

            # Inline autocomplete check: given the first 3 chars typed
            typed = target[: min(3, len(target))]
            p_preds = model.predict(
                cwd=ev.cwd,
                prev1=prev1,
                prev2=prev2,
                prev_exit=prev_exit,
                prefix=typed,
                k=1,
            )
            if p_preds and p_preds[0].command == target:
                prefix3_hits += 1

        if online_adapt:
            model.update(
                command=ev.command,
                cwd=ev.cwd,
                prev1=prev1,
                prev2=prev2,
                prev_exit=prev_exit,
                weight=1.0,
            )

        by_session_prev[sess] = (prev1, ev.command.strip(), ev.exit_code)

    if total == 0:
        return StatEvalMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    return StatEvalMetrics(
        num_samples=total,
        top1_exact=round(top1 / total, 4),
        top3_exact=round(top3 / total, 4),
        top5_exact=round(top5 / total, 4),
        mrr_at_5=round(mrr_sum / total, 4),
        top1_prefix=round(top1_prefix / total, 4),
        prefix3_top1_exact=round(prefix3_hits / total, 4),
    )
