"""Tests for evaluation metrics, promotion gating, and ModelRegistry."""

from __future__ import annotations

from pathlib import Path

from nxt.evaluation.metrics import evaluate_predictions, should_promote
from nxt.training.registry import ModelRegistry


def test_metrics_and_promotion_gate() -> None:
    baseline = evaluate_predictions(
        predictions=["git status", "ls -la", "python app.py"],
        targets=["git status", "git diff", "python test.py"],
    )
    candidate = evaluate_predictions(
        predictions=["git status", "git diff", "python test.py"],
        targets=["git status", "git diff", "python test.py"],
    )
    assert candidate.exact_match == 1.0
    assert candidate.prefix_match == 1.0
    assert should_promote(candidate, baseline, min_score_delta=0.05)
    assert not should_promote(baseline, candidate, min_score_delta=0.0)


def test_model_registry_lifecycle(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path / "models")
    src1 = tmp_path / "adapter1"
    src1.mkdir()
    (src1 / "adapter_config.json").write_text("{}", encoding="utf-8")

    v1 = registry.next_version()
    assert v1 == "v0001"
    registry.register_adapter(
        version=v1, base_model="test/model", source_dir=src1, metrics={"composite_score": 0.5}
    )
    registry.promote(v1)
    assert registry.get_active() is not None
    assert registry.get_active().version == "v0001"

    v2 = registry.next_version()
    assert v2 == "v0002"
    registry.register_adapter(
        version=v2, base_model="test/model", source_dir=src1, metrics={"composite_score": 0.7}
    )
    registry.promote(v2)
    assert registry.get_active().version == "v0002"

    statuses = {r.version: r.status for r in registry.list_versions()}
    assert statuses == {"v0001": "archived", "v0002": "active"}
