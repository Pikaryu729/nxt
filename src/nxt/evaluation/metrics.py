"""Offline metrics for shell command prediction and promotion gating."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from difflib import SequenceMatcher

from nxt.config import ContinualConfig


@dataclass(frozen=True, slots=True)
class EvalMetrics:
    """Evaluation summary over a validation set."""

    num_samples: int
    exact_match: float
    prefix_match: float
    token_accuracy: float
    char_similarity: float
    composite_score: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def _normalize(cmd: str) -> str:
    return " ".join(cmd.strip().split())


def _first_token(cmd: str) -> str:
    parts = _normalize(cmd).split(" ")
    return parts[0] if parts else ""


def _token_overlap(pred: str, target: str) -> float:
    p_toks = _normalize(pred).split(" ")
    t_toks = _normalize(target).split(" ")
    if not t_toks:
        return 1.0 if not p_toks else 0.0
    matches = sum(1 for p, t in zip(p_toks, t_toks, strict=False) if p == t)
    return matches / max(len(t_toks), len(p_toks))


def evaluate_predictions(
    predictions: list[str],
    targets: list[str],
    continual_cfg: ContinualConfig | None = None,
) -> EvalMetrics:
    """Compute exact match, command-prefix match, token accuracy, and edit similarity."""
    if len(predictions) != len(targets):
        raise ValueError(
            f"Length mismatch: {len(predictions)} predictions vs {len(targets)} targets"
        )
    if not targets:
        return EvalMetrics(
            num_samples=0,
            exact_match=0.0,
            prefix_match=0.0,
            token_accuracy=0.0,
            char_similarity=0.0,
            composite_score=0.0,
        )

    cfg = continual_cfg or ContinualConfig()
    exact_hits = 0
    prefix_hits = 0
    tok_scores: list[float] = []
    char_scores: list[float] = []

    for pred, target in zip(predictions, targets, strict=True):
        p_norm = _normalize(pred)
        t_norm = _normalize(target)
        if p_norm == t_norm:
            exact_hits += 1
        if _first_token(p_norm) == _first_token(t_norm) and t_norm != "":
            prefix_hits += 1
        tok_scores.append(_token_overlap(p_norm, t_norm))
        char_scores.append(SequenceMatcher(None, p_norm, t_norm).ratio())

    n = len(targets)
    exact_match = exact_hits / n
    prefix_match = prefix_hits / n
    token_accuracy = sum(tok_scores) / n
    char_similarity = sum(char_scores) / n

    weight_sum = cfg.exact_match_weight + cfg.prefix_match_weight
    if weight_sum > 0:
        composite = (
            cfg.exact_match_weight * exact_match + cfg.prefix_match_weight * prefix_match
        ) / weight_sum
    else:
        composite = exact_match

    return EvalMetrics(
        num_samples=n,
        exact_match=round(exact_match, 4),
        prefix_match=round(prefix_match, 4),
        token_accuracy=round(token_accuracy, 4),
        char_similarity=round(char_similarity, 4),
        composite_score=round(composite, 4),
    )


def should_promote(
    candidate: EvalMetrics,
    baseline: EvalMetrics | None,
    *,
    min_score_delta: float = 0.0,
) -> bool:
    """Decide whether a candidate adapter should replace the active adapter."""
    if baseline is None:
        return True
    return (candidate.composite_score - baseline.composite_score) >= min_score_delta
