"""Integration tests for the self-improvement loop, Colab export/import, and CLI."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from nxt.adapters.base import ShellEvent
from nxt.cli import app
from nxt.config import ContinualConfig, DatasetConfig, NxtConfig, ProjectConfig
from nxt.data.dataset import DatasetBundle, TrainingSample
from nxt.evaluation.metrics import EvalMetrics
from nxt.loop.self_improve import SelfImprovementLoop
from nxt.training.trainer import TrainingResult


class FakeHistoryAdapter:
    name = "fake-atuin"

    def __init__(self, events: list[ShellEvent]) -> None:
        self._events = events

    def is_available(self) -> bool:
        return True

    def fetch_since(
        self,
        since_timestamp_ns: int | None = None,
        limit: int | None = None,
    ) -> list[ShellEvent]:
        res = [
            e
            for e in self._events
            if since_timestamp_ns is None or e.timestamp_ns > since_timestamp_ns
        ]
        return res[:limit] if limit is not None else res


def _fake_train(
    bundle: DatasetBundle,
    run_dir: Path,
    resume_dir: Path | None,
) -> TrainingResult:
    adapter_dir = run_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    return TrainingResult(
        adapter_dir=adapter_dir,
        base_model="fake/base",
        train_samples=len(bundle.train),
        val_samples=len(bundle.val),
        train_loss=0.42,
        resumed_from=str(resume_dir) if resume_dir else None,
    )


def _make_config(tmp_path: Path, min_new_events: int = 5) -> NxtConfig:
    return NxtConfig(
        project=ProjectConfig(
            name="test-nxt",
            data_dir=tmp_path / "data",
            models_dir=tmp_path / "models",
            runs_dir=tmp_path / "runs",
        ),
        dataset=DatasetConfig(context_window=3, val_split=0.2, seed=42),
        continual=ContinualConfig(min_new_events=min_new_events, min_score_delta=0.01),
    )


def test_self_improvement_cycle_promote_and_reject(tmp_path: Path) -> None:
    events = [
        ShellEvent(
            id=f"e{i}",
            command=f"git step {i}",
            cwd="~/proj",
            exit_code=0,
            timestamp_ns=100 + i * 10,
            session="s1",
        )
        for i in range(10)
    ]
    adapter = FakeHistoryAdapter(events)
    cfg = _make_config(tmp_path, min_new_events=5)

    scores = iter([0.65, 0.40, 0.65])  # cycle 1 candidate; cycle 2 candidate then baseline

    def fake_eval(samples: list[TrainingSample], adapter_dir: Path | None) -> EvalMetrics:
        score = next(scores)
        return EvalMetrics(
            num_samples=len(samples),
            exact_match=score,
            prefix_match=score,
            token_accuracy=score,
            char_similarity=score,
            composite_score=score,
        )

    loop = SelfImprovementLoop(cfg, adapter=adapter, train_fn=_fake_train, eval_fn=fake_eval)

    # Cycle 1: enough events -> trains & promotes v0001
    r1 = loop.run_cycle()
    assert not r1.skipped
    assert r1.promoted
    assert r1.candidate_version == "v0001"
    assert loop.registry.get_active().version == "v0001"

    # Cycle 2 with no new events -> skipped
    r_skip = loop.run_cycle()
    assert r_skip.skipped

    # Add 6 more events, but candidate scores worse -> rejected, v0001 stays active
    for i in range(10, 16):
        events.append(
            ShellEvent(
                id=f"e{i}",
                command=f"pytest test_{i}.py",
                cwd="~/proj",
                exit_code=0,
                timestamp_ns=100 + i * 10,
                session="s2",
            )
        )
    r2 = loop.run_cycle()
    assert not r2.skipped
    assert not r2.promoted
    assert r2.candidate_version == "v0002"
    assert loop.registry.get_active().version == "v0001"


def test_colab_export_and_import_workflow(tmp_path: Path) -> None:
    events = [
        ShellEvent(
            id=f"e{i}",
            command=f"uv run pytest -k test_{i}",
            cwd="~/proj",
            exit_code=0,
            timestamp_ns=100 + i * 10,
            session="s1",
        )
        for i in range(8)
    ]
    cfg = _make_config(tmp_path)
    loop = SelfImprovementLoop(cfg, adapter=FakeHistoryAdapter(events))
    loop.ingest()

    bundle_dir = tmp_path / "colab_bundle"
    exp = loop.export_colab_bundle(bundle_dir)
    assert exp.train_samples > 0
    assert (bundle_dir / "dataset" / "train.jsonl").exists()
    assert (bundle_dir / "config.yaml").exists()
    assert (bundle_dir / "bundle_manifest.json").exists()

    # Simulate Colab producing an adapter + eval metrics
    colab_adapter = tmp_path / "colab_output_adapter"
    colab_adapter.mkdir()
    (colab_adapter / "adapter_config.json").write_text("{}", encoding="utf-8")

    metrics = EvalMetrics(
        num_samples=2,
        exact_match=0.5,
        prefix_match=1.0,
        token_accuracy=0.75,
        char_similarity=0.8,
        composite_score=0.7,
    )
    imp = loop.import_and_gate_adapter(
        colab_adapter,
        candidate_metrics=metrics,
        last_event_ts_ns=exp.last_event_ts_ns,
    )
    assert imp.promoted
    assert imp.candidate_version == "v0001"
    assert loop.registry.get_active().version == "v0001"


def test_cli_status_and_help(tmp_path: Path) -> None:
    runner = CliRunner()
    res = runner.invoke(app, ["--help"])
    assert res.exit_code == 0
    assert "export-colab" in res.output
    assert "import-adapter" in res.output

    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(
        f"project:\n  data_dir: {tmp_path}/data\n  models_dir: {tmp_path}/models\n",
        encoding="utf-8",
    )
    status_res = runner.invoke(app, ["status", "--config", str(cfg_file)])
    assert status_res.exit_code == 0
    assert "Stored Events" in status_res.output
