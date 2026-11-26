"""Self-improving continual learning orchestrator (local + Google Colab hybrid)."""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from nxt.adapters.atuin import AtuinAdapter
from nxt.adapters.base import HistoryAdapter
from nxt.config import NxtConfig
from nxt.data.dataset import DatasetBundle, TrainingSample, build_dataset
from nxt.data.sanitize import CommandSanitizer
from nxt.data.store import EventStore
from nxt.evaluation.metrics import EvalMetrics, evaluate_predictions, should_promote
from nxt.inference.predictor import ShellPredictor
from nxt.training.registry import AdapterRecord, ModelRegistry
from nxt.training.trainer import LoraTrainer, TrainingResult

TrainFn = Callable[[DatasetBundle, Path, Path | None], TrainingResult]
EvalFn = Callable[[list[TrainingSample], Path | None], EvalMetrics]


@dataclass(frozen=True, slots=True)
class IngestReport:
    source: str
    fetched: int
    dropped_by_sanitizer: int
    inserted: int
    total_stored: int
    new_watermark_ns: int | None


@dataclass(frozen=True, slots=True)
class ExportBundleReport:
    bundle_dir: Path
    train_samples: int
    val_samples: int
    included_active_adapter: str | None
    last_event_ts_ns: int


@dataclass(frozen=True, slots=True)
class CycleReport:
    run_id: str
    skipped: bool
    reason: str
    ingest: IngestReport | None = None
    candidate_version: str | None = None
    promoted: bool = False
    candidate_metrics: dict[str, Any] | None = None
    baseline_metrics: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SelfImprovementLoop:
    """Coordinates ingestion, sanitization, replay dataset creation, training, and gating.

    Supports two execution modes:
    1. **Hybrid Colab mode (recommended when using Google Colab GPUs)**:
       - Local: `ingest()` -> `export_colab_bundle()` (syncs sanitized JSONL + config to Drive)
       - Colab: runs `notebooks/finetune_colab.ipynb` to produce a candidate LoRA adapter
       - Local: `import_and_gate_adapter()` evaluates candidate vs active and promotes if better
    2. **End-to-end local mode**:
       - `run_cycle()` performs ingest -> dataset -> train -> eval -> promote in one pass.
    """

    def __init__(
        self,
        config: NxtConfig,
        *,
        adapter: HistoryAdapter | None = None,
        store: EventStore | None = None,
        registry: ModelRegistry | None = None,
        sanitizer: CommandSanitizer | None = None,
        train_fn: TrainFn | None = None,
        eval_fn: EvalFn | None = None,
    ) -> None:
        self.config = config
        self.adapter = adapter or AtuinAdapter(
            db_path=config.atuin.db_path,
            include_failed=config.atuin.include_failed_commands,
            min_command_length=config.atuin.min_command_length,
            max_command_length=config.atuin.max_command_length,
        )
        self.store = store or EventStore(config.project.data_dir / "events.db")
        self.registry = registry or ModelRegistry(config.project.models_dir)
        self.sanitizer = sanitizer or CommandSanitizer(config.sanitize)
        self._train_fn = train_fn
        self._eval_fn = eval_fn

    def ingest(self, *, limit: int | None = None) -> IngestReport:
        """Incrementally pull new shell history from the adapter, sanitize, and store."""
        watermark = self.store.get_watermark(self.adapter.name)
        raw_events = self.adapter.fetch_since(since_timestamp_ns=watermark, limit=limit)
        cleaned, dropped = self.sanitizer.sanitize_batch(raw_events)
        inserted = self.store.upsert_events(cleaned)

        new_watermark = watermark
        if raw_events:
            max_ts = max(ev.timestamp_ns for ev in raw_events)
            self.store.set_watermark(self.adapter.name, max_ts)
            new_watermark = max_ts

        return IngestReport(
            source=self.adapter.name,
            fetched=len(raw_events),
            dropped_by_sanitizer=dropped,
            inserted=inserted,
            total_stored=self.store.count_events(),
            new_watermark_ns=new_watermark,
        )

    def build_current_dataset(self, *, full_rebuild: bool = False) -> tuple[DatasetBundle, int]:
        """Build a replay-mixed DatasetBundle from stored events and feedback."""
        all_events = self.store.list_events()
        if not all_events:
            return DatasetBundle(train=[], val=[]), 0

        last_trained_ts = None if full_rebuild else self.store.get_last_trained_timestamp()
        feedback = (
            self.store.list_feedback(since_timestamp_ns=last_trained_ts)
            if self.config.continual.use_feedback
            else []
        )
        bundle = build_dataset(
            all_events,
            self.config.dataset,
            new_since_timestamp_ns=last_trained_ts,
            feedback=feedback,
        )
        max_ts = max(ev.timestamp_ns for ev in all_events)
        return bundle, max_ts

    def export_colab_bundle(
        self,
        output_dir: Path,
        *,
        full_rebuild: bool = False,
        config_override: dict[str, Any] | None = None,
    ) -> ExportBundleReport:
        """Export a self-contained, sanitized bundle ready to upload to Google Drive / Colab."""
        bundle, max_ts = self.build_current_dataset(full_rebuild=full_rebuild)
        if not bundle.train:
            raise ValueError("No training samples available to export. Run `nxt ingest` first.")

        output_dir.mkdir(parents=True, exist_ok=True)
        bundle.write_jsonl(output_dir / "dataset")

        active = self.registry.get_active()
        included_active: str | None = None
        if active is not None and self.config.training.resume_from_active_adapter:
            src_adapter = Path(active.adapter_path)
            if src_adapter.exists():
                dst_adapter = output_dir / "active_adapter"
                if dst_adapter.exists():
                    shutil.rmtree(dst_adapter)
                shutil.copytree(src_adapter, dst_adapter)
                included_active = active.version

        cfg_data = self.config.model_dump(mode="json")
        if config_override:
            cfg_data.update(config_override)
        with (output_dir / "config.yaml").open("w", encoding="utf-8") as fh:
            yaml.safe_dump(cfg_data, fh, sort_keys=False)

        manifest = {
            "exported_at_ns": time.time_ns(),
            "base_model": self.config.model.base_model,
            "train_samples": len(bundle.train),
            "val_samples": len(bundle.val),
            "included_active_adapter": included_active,
            "last_event_ts_ns": max_ts,
        }
        with (output_dir / "bundle_manifest.json").open("w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)

        return ExportBundleReport(
            bundle_dir=output_dir,
            train_samples=len(bundle.train),
            val_samples=len(bundle.val),
            included_active_adapter=included_active,
            last_event_ts_ns=max_ts,
        )

    def import_and_gate_adapter(
        self,
        adapter_dir: Path,
        *,
        val_samples: list[TrainingSample] | None = None,
        candidate_metrics: EvalMetrics | None = None,
        last_event_ts_ns: int | None = None,
        force_promote: bool = False,
        notes: str = "imported from Colab",
    ) -> CycleReport:
        """Register a trained LoRA adapter (e.g. from Colab), evaluate it, and gate promotion."""
        run_id = f"import-{time.strftime('%Y%m%d-%H%M%S')}"
        if not adapter_dir.exists():
            raise FileNotFoundError(f"Adapter directory not found: {adapter_dir}")

        if val_samples is None:
            bundle, detected_ts = self.build_current_dataset(full_rebuild=False)
            val_samples = bundle.val
            if last_event_ts_ns is None:
                last_event_ts_ns = detected_ts

        active = self.registry.get_active()
        baseline_metrics: EvalMetrics | None = None
        if candidate_metrics is None and val_samples:
            candidate_metrics = self._evaluate(val_samples, adapter_dir)
            if active is not None:
                baseline_metrics = self._evaluate(val_samples, Path(active.adapter_path))
        elif active is not None and active.metrics:
            baseline_metrics = EvalMetrics(
                num_samples=int(active.metrics.get("num_samples", 0)),
                exact_match=float(active.metrics.get("exact_match", 0.0)),
                prefix_match=float(active.metrics.get("prefix_match", 0.0)),
                token_accuracy=float(active.metrics.get("token_accuracy", 0.0)),
                char_similarity=float(active.metrics.get("char_similarity", 0.0)),
                composite_score=float(active.metrics.get("composite_score", 0.0)),
            )

        version = self.registry.next_version()
        self.registry.register_adapter(
            version=version,
            base_model=self.config.model.base_model,
            source_dir=adapter_dir,
            metrics=candidate_metrics.to_dict() if candidate_metrics else {},
            notes=notes,
        )

        promoted = force_promote or (
            candidate_metrics is None
            or should_promote(
                candidate_metrics,
                baseline_metrics,
                min_score_delta=self.config.continual.min_score_delta,
            )
        )
        if promoted:
            self.registry.promote(version)
        else:
            self.registry.mark_rejected(
                version,
                reason="Candidate did not beat active adapter on validation gate",
            )

        if last_event_ts_ns:
            self.store.record_training_run(
                run_id=run_id,
                last_trained_event_ts_ns=last_event_ts_ns,
                num_events=self.store.count_events(),
                adapter_version=version,
                promoted=promoted,
            )

        return CycleReport(
            run_id=run_id,
            skipped=False,
            reason="promoted" if promoted else "rejected_by_eval_gate",
            candidate_version=version,
            promoted=promoted,
            candidate_metrics=candidate_metrics.to_dict() if candidate_metrics else None,
            baseline_metrics=baseline_metrics.to_dict() if baseline_metrics else None,
        )

    def run_cycle(self, *, force: bool = False) -> CycleReport:
        """Run a full local continual learning cycle: ingest -> dataset -> train -> eval -> gate."""
        run_id = f"cycle-{time.strftime('%Y%m%d-%H%M%S')}"
        ingest_report = self.ingest()

        last_trained_ts = self.store.get_last_trained_timestamp()
        new_events_count = self.store.count_events(since_timestamp_ns=last_trained_ts)
        if not force and new_events_count < self.config.continual.min_new_events:
            return CycleReport(
                run_id=run_id,
                skipped=True,
                reason=(
                    f"Only {new_events_count} new events since last train "
                    f"(threshold: {self.config.continual.min_new_events})."
                ),
                ingest=ingest_report,
            )

        bundle, max_ts = self.build_current_dataset(full_rebuild=False)
        if not bundle.train:
            return CycleReport(
                run_id=run_id,
                skipped=True,
                reason="Not enough session pairs to build training samples yet.",
                ingest=ingest_report,
            )

        run_dir = self.config.project.runs_dir / run_id
        bundle.write_jsonl(run_dir / "dataset")

        active: AdapterRecord | None = self.registry.get_active()
        resume_dir = (
            Path(active.adapter_path)
            if active is not None and self.config.training.resume_from_active_adapter
            else None
        )

        train_result = self._train(bundle, run_dir, resume_dir)

        candidate_metrics = (
            self._evaluate(bundle.val, train_result.adapter_dir) if bundle.val else None
        )
        baseline_metrics = (
            self._evaluate(bundle.val, Path(active.adapter_path))
            if bundle.val and active is not None
            else None
        )

        version = self.registry.next_version()
        self.registry.register_adapter(
            version=version,
            base_model=self.config.model.base_model,
            source_dir=train_result.adapter_dir,
            metrics=candidate_metrics.to_dict() if candidate_metrics else {},
            notes=f"run_id={run_id}",
        )

        promoted = candidate_metrics is None or should_promote(
            candidate_metrics,
            baseline_metrics,
            min_score_delta=self.config.continual.min_score_delta,
        )
        if promoted:
            self.registry.promote(version)
        else:
            self.registry.mark_rejected(
                version,
                reason="Candidate did not meet validation promotion gate",
            )

        self.store.record_training_run(
            run_id=run_id,
            last_trained_event_ts_ns=max_ts,
            num_events=new_events_count,
            adapter_version=version,
            promoted=promoted,
        )

        report = CycleReport(
            run_id=run_id,
            skipped=False,
            reason="promoted" if promoted else "rejected_by_eval_gate",
            ingest=ingest_report,
            candidate_version=version,
            promoted=promoted,
            candidate_metrics=candidate_metrics.to_dict() if candidate_metrics else None,
            baseline_metrics=baseline_metrics.to_dict() if baseline_metrics else None,
        )
        with (run_dir / "cycle_report.json").open("w", encoding="utf-8") as fh:
            json.dump(report.to_dict(), fh, indent=2)
        return report

    def _train(
        self,
        bundle: DatasetBundle,
        run_dir: Path,
        resume_dir: Path | None,
    ) -> TrainingResult:
        if self._train_fn is not None:
            return self._train_fn(bundle, run_dir, resume_dir)
        trainer = LoraTrainer(self.config)
        return trainer.train(bundle, run_dir, resume_adapter_dir=resume_dir)

    def _evaluate(
        self,
        val_samples: list[TrainingSample],
        adapter_dir: Path | None,
    ) -> EvalMetrics:
        if self._eval_fn is not None:
            return self._eval_fn(val_samples, adapter_dir)
        predictor = ShellPredictor(self.config, adapter_dir=adapter_dir)
        preds = [predictor.predict(s.prompt, num_candidates=1)[0] for s in val_samples]
        targets = [s.completion for s in val_samples]
        return evaluate_predictions(preds, targets, self.config.continual)
