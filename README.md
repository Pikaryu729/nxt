# `nxt` — Self-Improving Local LLM for Shell Command Prediction

`nxt` is a modular machine learning project for fine-tuning a small local LLM (default: `Qwen/Qwen2.5-Coder-0.5B` with LoRA) to predict your next shell command, powered by an incremental **Atuin** adapter and a continual self-improvement loop.

Designed for a **Local + Google Colab GPU** workflow:
- **Local machine**: Incrementally pulls history from Atuin (read-only), redacts secrets/PII, builds experience-replay datasets, tracks explicit user feedback, gates/promotes LoRA adapters, and runs local inference.
- **Google Colab (AI Pro GPUs)**: Fine-tunes the LoRA adapter quickly on L4/A100/T4 GPUs using only the sanitized dataset bundle—your raw Atuin database never leaves your machine.

---

## Architecture

```
Atuin SQLite (read-only)
        │  incremental watermark
        ▼
  AtuinAdapter  ──▶  CommandSanitizer (secret + home-path redaction)
                            │
                            ▼
                     EventStore (data/events.db) ◀── explicit user feedback
                            │
                            ▼
              DatasetBuilder (session windows + experience replay)
                            │
            ┌───────────────┴───────────────┐
            ▼                               ▼
   Local export-colab                 Local `nxt cycle`
   (Drive + Colab GPU)                (CPU / local GPU)
            │                               │
            └───────────────┬───────────────┘
                            ▼
             Eval Gate (exact match + prefix match)
                            │
                            ▼
            ModelRegistry (active LoRA adapter promotion)
                            │
                            ▼
                    ShellPredictor (local)
```

---

## Quickstart

### 1. Install dependencies (using `uv`)

```bash
# Core + dev tools (fast, lightweight — no PyTorch download required)
uv sync --extra dev

# Optional: include PyTorch + Transformers + PEFT for local training/inference
uv sync --extra dev --extra train
```

### 2. Ingest shell history from Atuin

```bash
uv run nxt ingest
uv run nxt status
```

`AtuinAdapter` auto-discovers your Atuin database via:
1. `atuin.db_path` in your YAML config
2. `$ATUIN_DB_PATH`
3. `db_path` in `~/.config/atuin/config.toml`
4. `~/.local/share/atuin/history.db`

It opens SQLite strictly **read-only** (and falls back to a temporary snapshot if locked by a live shell).

### 3. Fine-tune on Google Colab (AI Pro GPU)

```bash
# 1. Export a sanitized bundle (dataset + colab_gpu.yaml + current active adapter)
uv run nxt export-colab --config configs/colab_gpu.yaml --output data/colab_bundle

# 2. Upload `data/colab_bundle` to Google Drive at `MyDrive/nxt/colab_bundle`
# 3. Open `notebooks/finetune_colab.ipynb` in Colab (L4/A100 GPU) and run all cells
# 4. Download `MyDrive/nxt/output/adapter` and `eval_metrics.json`, then gate & promote locally:
uv run nxt import-adapter ./adapter --metrics ./eval_metrics.json
```

### 4. Predict & Keep Learning Over Time

```bash
# Predict next command from recent context
uv run nxt predict --cwd "~/Projects/nxt" "git status" "git add ."

# Log explicit feedback (accepted or corrected command)
uv run nxt feedback --predicted "git push" --actual "git commit -m 'wip'" --rejected

# Check when enough new Atuin commands have accumulated for the next fine-tune cycle
uv run nxt status
```

---

## Project Layout

```
nxt/
├── configs/
│   ├── base.yaml            # Default settings
│   ├── colab_gpu.yaml       # Tuned for Google Colab L4/A100/T4 GPUs
│   └── small_cpu.yaml       # Lightweight SmolLM2-135M CPU config
├── notebooks/
│   └── finetune_colab.ipynb # Ready-to-run Colab fine-tuning & eval notebook
├── src/nxt/
│   ├── adapters/            # HistoryAdapter protocol & AtuinAdapter
│   ├── data/                # Sanitizer, SQLite EventStore, replay DatasetBuilder
│   ├── training/            # LoRA trainer & ModelRegistry
│   ├── evaluation/          # Exact/prefix/token/char metrics & promotion gate
│   ├── inference/           # Local ShellPredictor
│   ├── loop/                # SelfImprovementLoop orchestrator
│   └── cli.py               # `nxt` CLI
└── tests/                   # Unit & integration tests
```

## Development

```bash
make test   # Run pytest suite
make lint   # Run ruff linter
```
