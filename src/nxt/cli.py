"""Command-line interface for nxt."""

from __future__ import annotations

import json
import time
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from nxt.adapters.atuin import AtuinAdapter
from nxt.adapters.base import HistoryAdapter, ShellEvent
from nxt.adapters.bash import BashHistoryAdapter
from nxt.config import NxtConfig, load_config
from nxt.data.dataset import DatasetBundle, format_prompt
from nxt.data.store import EventStore, FeedbackRecord
from nxt.evaluation.metrics import EvalMetrics, evaluate_predictions
from nxt.inference.predictor import ShellPredictor
from nxt.loop.self_improve import SelfImprovementLoop
from nxt.models.markov import MarkovModel, evaluate_markov
from nxt.training.registry import ModelRegistry
from nxt.training.trainer import LoraTrainer

app = typer.Typer(
    name="nxt",
    help="Self-improving local shell command prediction (statistical + LLM, Atuin + Bash).",
    no_args_is_help=True,
)
console = Console()


def _resolve_adapter(cfg: NxtConfig, source: str) -> HistoryAdapter:
    atuin = AtuinAdapter(
        db_path=cfg.atuin.db_path,
        include_failed=cfg.atuin.include_failed_commands,
        min_command_length=cfg.atuin.min_command_length,
        max_command_length=cfg.atuin.max_command_length,
    )
    bash = BashHistoryAdapter(
        min_command_length=cfg.atuin.min_command_length,
        max_command_length=cfg.atuin.max_command_length,
    )
    if source == "atuin":
        return atuin
    if source == "bash":
        return bash
    if source == "auto":
        return atuin if atuin.is_available() else bash
    raise typer.BadParameter(f"Unknown source '{source}'. Choose from: auto, atuin, bash.")


@app.command()
def ingest(
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to YAML config"),
    source: str = typer.Option(
        "auto", "--source", "-s", help="History source: auto (Atuin then Bash), atuin, or bash"
    ),
    limit: int | None = typer.Option(None, "--limit", help="Max events to fetch in this pass"),
) -> None:
    """Incrementally ingest and sanitize new shell commands from Atuin or Bash."""
    cfg = load_config(config_path)
    adapter = _resolve_adapter(cfg, source)
    loop = SelfImprovementLoop(cfg, adapter=adapter)
    report = loop.ingest(limit=limit)
    console.print(
        f"[green]Ingested[/green] {report.inserted} new events from [cyan]{report.source}[/cyan] "
        f"(fetched={report.fetched}, dropped={report.dropped_by_sanitizer}, "
        f"total_stored={report.total_stored})"
    )


@app.command("stat-train")
def stat_train(
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to YAML config"),
    output: Path | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Output path for stat_model.json (defaults to models/stat_model.json)",
    ),
    val_split: float = typer.Option(
        0.15, "--val-split", help="Hold out the last fraction chronologically for evaluation"
    ),
    online_adapt: bool = typer.Option(
        True, "--online-adapt/--no-online-adapt", help="Evaluate continual online adaptation on val"
    ),
) -> None:
    """Train & evaluate the fast Markov + Frecency statistical model, then save for Rust client."""
    cfg = load_config(config_path)
    store = EventStore(cfg.project.data_dir / "events.db")
    events = store.list_events()
    if len(events) < 5:
        console.print("[yellow]Not enough stored events. Run `nxt ingest` first.[/yellow]")
        raise typer.Exit(code=1)

    model_path = output or (cfg.project.models_dir / "stat_model.json")

    # 1. Chronological train/val evaluation
    split_idx = max(2, int(len(events) * (1.0 - val_split)))
    train_events = events[:split_idx]
    val_events = events[split_idx:]

    eval_model = MarkovModel().fit(train_events)
    metrics = evaluate_markov(eval_model, val_events, online_adapt=online_adapt)

    # 2. Fit final production model on all events so the Rust client has full memory
    full_model = MarkovModel().fit(events)
    full_model.save(model_path)

    table = Table(title="Statistical Model Trained & Evaluated")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="white")
    table.add_row("Total Stored Events", str(len(events)))
    table.add_row("Val Samples", str(metrics.num_samples))
    table.add_row("Top-1 Exact Match", f"{metrics.top1_exact * 100:.1f}%")
    table.add_row("Top-3 Recall", f"{metrics.top3_exact * 100:.1f}%")
    table.add_row("Top-5 Recall", f"{metrics.top5_exact * 100:.1f}%")
    table.add_row("MRR@5", f"{metrics.mrr_at_5:.4f}")
    table.add_row("Top-1 Command Prefix", f"{metrics.top1_prefix * 100:.1f}%")
    table.add_row("3-Char Autocomplete Top-1", f"{metrics.prefix3_top1_exact * 100:.1f}%")
    table.add_row("Saved Model", f"{model_path} ({model_path.stat().st_size / 1024:.1f} KB)")
    console.print(table)


@app.command("stat-predict")
def stat_predict(
    prev1: str = typer.Option("", "--prev", help="Most recent command"),
    prev2: str = typer.Option("", "--prev2", help="Second most recent command"),
    cwd: str = typer.Option("~", "--cwd", help="Current working directory"),
    prev_exit: int = typer.Option(0, "--exit", help="Exit code of previous command"),
    prefix: str = typer.Option("", "--prefix", help="Currently typed command prefix"),
    k: int = typer.Option(5, "--k", help="Number of predictions"),
    model_path: Path = typer.Option(
        Path("models/stat_model.json"), "--model", "-m", help="Path to stat_model.json"
    ),
) -> None:
    """Predict next shell commands using the statistical Markov + Frecency model."""
    model = MarkovModel.load(model_path)
    preds = model.predict(
        cwd=cwd,
        prev1=prev1,
        prev2=prev2,
        prev_exit=prev_exit,
        prefix=prefix,
        k=k,
    )
    for idx, pred in enumerate(preds, start=1):
        console.print(f"{idx}. {pred.command}  [dim](score={pred.score:.4f})[/dim]")


@app.command()
def dataset(
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to YAML config"),
    output_dir: Path = typer.Option(
        Path("data/dataset"), "--output", "-o", help="Output directory for JSONL splits"
    ),
    full_rebuild: bool = typer.Option(
        False, "--full", help="Rebuild from all stored events instead of incremental replay mix"
    ),
) -> None:
    """Build sanitized train/val JSONL datasets with experience replay."""
    cfg = load_config(config_path)
    loop = SelfImprovementLoop(cfg)
    bundle, _ = loop.build_current_dataset(full_rebuild=full_rebuild)
    train_path, val_path = bundle.write_jsonl(output_dir)
    console.print(
        f"[green]Dataset written[/green]: train={len(bundle.train)} ({train_path}), "
        f"val={len(bundle.val)} ({val_path})"
    )


@app.command("export-colab")
def export_colab(
    config_path: Path | None = typer.Option(
        Path("configs/colab_gpu.yaml"), "--config", "-c", help="Config to bundle for Colab"
    ),
    output_dir: Path = typer.Option(
        Path("data/colab_bundle"),
        "--output",
        "-o",
        help="Bundle directory to upload/sync to Google Drive",
    ),
    full_rebuild: bool = typer.Option(
        False, "--full", help="Export full dataset instead of replay mix"
    ),
) -> None:
    """Export a sanitized dataset + config + active adapter bundle for Google Colab GPU training."""
    cfg = load_config(config_path)
    loop = SelfImprovementLoop(cfg)
    report = loop.export_colab_bundle(output_dir, full_rebuild=full_rebuild)
    console.print(
        f"[green]Colab bundle ready[/green] at {report.bundle_dir} "
        f"(train={report.train_samples}, val={report.val_samples}, "
        f"resuming_adapter={report.included_active_adapter or 'none'})"
    )


@app.command("import-adapter")
def import_adapter(
    adapter_dir: Path = typer.Argument(
        ..., help="Path to trained LoRA adapter downloaded from Colab"
    ),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to YAML config"),
    metrics_file: Path | None = typer.Option(
        None, "--metrics", "-m", help="Optional eval_metrics.json produced on Colab"
    ),
    force_promote: bool = typer.Option(
        False, "--force-promote", help="Promote without running local evaluation"
    ),
) -> None:
    """Import a LoRA adapter trained on Colab into the local registry with eval gating."""
    cfg = load_config(config_path)
    loop = SelfImprovementLoop(cfg)
    metrics: EvalMetrics | None = None
    if metrics_file is not None and metrics_file.exists():
        raw = json.loads(metrics_file.read_text(encoding="utf-8"))
        metrics = EvalMetrics(
            num_samples=int(raw["num_samples"]),
            exact_match=float(raw["exact_match"]),
            prefix_match=float(raw["prefix_match"]),
            token_accuracy=float(raw["token_accuracy"]),
            char_similarity=float(raw["char_similarity"]),
            composite_score=float(raw["composite_score"]),
        )
    report = loop.import_and_gate_adapter(
        adapter_dir,
        candidate_metrics=metrics,
        force_promote=force_promote,
    )
    status = "[green]PROMOTED[/green]" if report.promoted else "[yellow]REJECTED[/yellow]"
    console.print(f"Adapter {report.candidate_version}: {status} ({report.reason})")


@app.command()
def train(
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to YAML config"),
    dataset_dir: Path = typer.Option(
        Path("data/dataset"), "--dataset", "-d", help="Directory containing train.jsonl / val.jsonl"
    ),
    output_dir: Path = typer.Option(
        Path("runs/manual"), "--output", "-o", help="Output directory for trained adapter"
    ),
    resume_adapter: Path | None = typer.Option(
        None, "--resume-adapter", help="Optional existing LoRA adapter directory to continue from"
    ),
) -> None:
    """Fine-tune the LoRA adapter on a prepared JSONL dataset (ideal on Google Colab GPU)."""
    cfg = load_config(config_path)
    bundle = DatasetBundle.read_jsonl(dataset_dir)
    trainer = LoraTrainer(cfg)
    result = trainer.train(bundle, output_dir, resume_adapter_dir=resume_adapter)
    console.print(
        f"[green]Training complete[/green]: adapter saved to {result.adapter_dir} "
        f"(train_samples={result.train_samples}, loss={result.train_loss})"
    )


@app.command("eval")
def evaluate(
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to YAML config"),
    dataset_dir: Path = typer.Option(
        Path("data/dataset"), "--dataset", "-d", help="Directory containing val.jsonl"
    ),
    adapter_dir: Path | None = typer.Option(
        None, "--adapter", "-a", help="Adapter directory (defaults to active registry adapter)"
    ),
    output_json: Path | None = typer.Option(
        None, "--output-json", help="Optional path to write evaluation metrics JSON"
    ),
) -> None:
    """Evaluate a base model or LoRA adapter on val.jsonl."""
    cfg = load_config(config_path)
    bundle = DatasetBundle.read_jsonl(dataset_dir)
    if not bundle.val:
        console.print("[yellow]Validation split is empty.[/yellow]")
        raise typer.Exit(code=1)

    if adapter_dir is None:
        active = ModelRegistry(cfg.project.models_dir).get_active()
        adapter_dir = Path(active.adapter_path) if active else None

    predictor = ShellPredictor(cfg, adapter_dir=adapter_dir)
    preds = [predictor.predict(s.prompt, num_candidates=1)[0] for s in bundle.val]
    targets = [s.completion for s in bundle.val]
    metrics = evaluate_predictions(preds, targets, cfg.continual)

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(metrics.to_dict(), indent=2), encoding="utf-8")

    console.print(json.dumps(metrics.to_dict(), indent=2))


@app.command()
def predict(
    recent: list[str] = typer.Argument(..., help="Recent commands in chronological order"),
    cwd: str = typer.Option("~", "--cwd", help="Current working directory"),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to YAML config"),
    adapter_dir: Path | None = typer.Option(
        None, "--adapter", "-a", help="Adapter directory (defaults to active registry adapter)"
    ),
    candidates: int = typer.Option(3, "--k", help="Number of candidates to generate"),
) -> None:
    """Predict the next shell command given recent command context."""
    cfg = load_config(config_path)
    events = [
        ShellEvent(
            id=f"ctx-{i}",
            command=cmd,
            cwd=cwd,
            exit_code=0,
            timestamp_ns=i + 1,
        )
        for i, cmd in enumerate(recent)
    ]
    prompt = format_prompt(
        events,
        current_cwd=cwd,
        include_cwd=cfg.dataset.include_cwd,
        include_exit_code=cfg.dataset.include_exit_code,
    )
    if adapter_dir is None:
        active = ModelRegistry(cfg.project.models_dir).get_active()
        adapter_dir = Path(active.adapter_path) if active else None
    predictor = ShellPredictor(cfg, adapter_dir=adapter_dir)
    preds = predictor.predict(prompt, num_candidates=candidates)
    for idx, cmd in enumerate(preds, start=1):
        console.print(f"{idx}. {cmd}")


@app.command()
def feedback(
    predicted: str = typer.Option(..., "--predicted", help="Command predicted by nxt"),
    actual: str = typer.Option(..., "--actual", help="Command actually executed by the user"),
    prompt: str = typer.Option("", "--prompt", help="Formatted prompt context"),
    accepted: bool = typer.Option(
        False, "--accepted/--rejected", help="Whether suggestion was accepted"
    ),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to YAML config"),
) -> None:
    """Record explicit accept/reject feedback to fuel future self-improvement cycles."""
    cfg = load_config(config_path)
    store = EventStore(cfg.project.data_dir / "events.db")
    active = ModelRegistry(cfg.project.models_dir).get_active()
    store.add_feedback(
        FeedbackRecord(
            prompt=prompt,
            predicted_command=predicted,
            actual_command=actual,
            accepted=accepted,
            adapter_version=active.version if active else "",
            timestamp_ns=time.time_ns(),
        )
    )
    console.print("[green]Feedback recorded.[/green]")


@app.command()
def cycle(
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to YAML config"),
    force: bool = typer.Option(False, "--force", help="Run even if below min_new_events threshold"),
) -> None:
    """Run an end-to-end local self-improvement cycle (ingest -> train -> eval -> promote)."""
    cfg = load_config(config_path)
    loop = SelfImprovementLoop(cfg)
    report = loop.run_cycle(force=force)
    console.print(json.dumps(report.to_dict(), indent=2))


@app.command()
def status(
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Path to YAML config"),
) -> None:
    """Show stored events, pending events since last train, and active adapter version."""
    cfg = load_config(config_path)
    store = EventStore(cfg.project.data_dir / "events.db")
    registry = ModelRegistry(cfg.project.models_dir)

    total = store.count_events()
    last_trained = store.get_last_trained_timestamp()
    pending = store.count_events(since_timestamp_ns=last_trained)
    fb_count = len(store.list_feedback())
    active = registry.get_active()
    versions = registry.list_versions()

    # Live shell client feedback telemetry (data/feedback.jsonl)
    client_fb_total = 0
    client_fb_accepted = 0
    fb_jsonl = cfg.project.data_dir / "feedback.jsonl"
    if fb_jsonl.exists():
        for line in fb_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                client_fb_total += 1
                if rec.get("accepted"):
                    client_fb_accepted += 1
            except json.JSONDecodeError:
                continue

    stat_model_path = cfg.project.models_dir / "stat_model.json"
    stat_status = (
        f"ready ({stat_model_path.stat().st_size / 1024:.1f} KB)"
        if stat_model_path.exists()
        else "not trained yet (run `nxt stat-train`)"
    )

    table = Table(title="nxt Status")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="white")
    table.add_row("Base Model (LLM)", cfg.model.base_model)
    table.add_row("Statistical Model", stat_status)
    table.add_row("Stored Events", str(total))
    table.add_row(
        "New Events Since Last Train",
        f"{pending} / {cfg.continual.min_new_events} threshold",
    )
    table.add_row("Feedback Records (DB)", str(fb_count))
    if client_fb_total > 0:
        acc_pct = 100.0 * client_fb_accepted / client_fb_total
        table.add_row(
            "Live Shell Acceptance Rate",
            f"{client_fb_accepted}/{client_fb_total} ({acc_pct:.1f}%)",
        )
    else:
        table.add_row("Live Shell Acceptance Rate", "no shell feedback yet")
    table.add_row("Active LoRA Adapter", active.version if active else "none (base model)")
    table.add_row("Registered Adapters", str(len(versions)))
    table.add_row(
        "Ready for Next Fine-Tune?",
        "YES — run `nxt export-colab` or `nxt cycle`"
        if pending >= cfg.continual.min_new_events
        else "no",
    )
    console.print(table)
