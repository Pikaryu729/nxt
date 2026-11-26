"""Configuration models and YAML loader for nxt."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class ProjectConfig(BaseModel):
    name: str = "nxt"
    data_dir: Path = Path("data")
    models_dir: Path = Path("models")
    runs_dir: Path = Path("runs")


class AtuinConfig(BaseModel):
    db_path: Path | None = None
    include_failed_commands: bool = False
    min_command_length: int = Field(default=2, ge=1)
    max_command_length: int = Field(default=512, ge=16)


class SanitizeConfig(BaseModel):
    redact_secrets: bool = True
    redact_home_paths: bool = True
    drop_on_secret: bool = False
    ignored_prefixes: list[str] = Field(
        default_factory=lambda: ["export ", "passwd", "ssh-add", "gpg ", "history"]
    )


class DatasetConfig(BaseModel):
    context_window: int = Field(default=5, ge=1, le=50)
    include_cwd: bool = True
    include_exit_code: bool = True
    val_split: float = Field(default=0.1, ge=0.0, lt=0.5)
    seed: int = 42
    replay_ratio: float = Field(default=0.35, ge=0.0, le=1.0)
    max_replay_samples: int = Field(default=2000, ge=0)


class ModelConfig(BaseModel):
    base_model: str = "Qwen/Qwen2.5-Coder-0.5B"
    max_seq_length: int = Field(default=384, ge=64)
    device: Literal["auto", "cuda", "mps", "xpu", "cpu"] = "auto"
    dtype: Literal["auto", "bf16", "fp16", "fp32"] = "auto"


class LoraConfig(BaseModel):
    r: int = Field(default=16, ge=1)
    alpha: int = Field(default=32, ge=1)
    dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    target_modules: list[str] = Field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )


class TrainingConfig(BaseModel):
    epochs: int = Field(default=2, ge=1)
    batch_size: int = Field(default=4, ge=1)
    gradient_accumulation_steps: int = Field(default=4, ge=1)
    learning_rate: float = Field(default=2.0e-4, gt=0.0)
    warmup_ratio: float = Field(default=0.05, ge=0.0, lt=1.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    logging_steps: int = Field(default=10, ge=1)
    resume_from_active_adapter: bool = True


class ContinualConfig(BaseModel):
    min_new_events: int = Field(default=50, ge=1)
    min_score_delta: float = 0.0
    exact_match_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    prefix_match_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    use_feedback: bool = True


class NxtConfig(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    atuin: AtuinConfig = Field(default_factory=AtuinConfig)
    sanitize: SanitizeConfig = Field(default_factory=SanitizeConfig)
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    lora: LoraConfig = Field(default_factory=LoraConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    continual: ContinualConfig = Field(default_factory=ContinualConfig)


DEFAULT_CONFIG_PATH = Path("configs/base.yaml")


def load_config(path: Path | str | None = None) -> NxtConfig:
    """Load configuration from a YAML file, falling back to defaults."""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.exists():
        if path is not None:
            raise FileNotFoundError(f"Config file not found: {config_path}")
        return NxtConfig()
    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return NxtConfig.model_validate(raw)
