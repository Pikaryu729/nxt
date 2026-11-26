"""LoRA fine-tuning trainer for small local LLMs (Colab GPU & local CPU/MPS/XPU)."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from nxt.config import NxtConfig
from nxt.data.dataset import DatasetBundle, TrainingSample


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """Output metadata from a completed LoRA fine-tuning run."""

    adapter_dir: Path
    base_model: str
    train_samples: int
    val_samples: int
    train_loss: float | None
    resumed_from: str | None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["adapter_dir"] = str(self.adapter_dir)
        return data


def _require_train_deps() -> tuple[Any, Any, Any]:
    try:
        import peft
        import torch
        import transformers
    except ImportError as exc:
        raise RuntimeError(
            "Training dependencies are not installed. "
            "Install them with `uv sync --extra train` or `pip install -e '.[train]'`."
        ) from exc
    return torch, transformers, peft


def resolve_device_and_dtype(config: NxtConfig) -> tuple[str, Any]:
    """Select the best available device and torch dtype."""
    torch, _, _ = _require_train_deps()

    device = config.model.device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            device = "xpu"
        else:
            device = "cpu"

    dtype_name = config.model.dtype
    if dtype_name == "auto":
        if device == "cuda" and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        elif device in ("cuda", "mps"):
            dtype = torch.float16
        else:
            dtype = torch.float32
    elif dtype_name == "bf16":
        dtype = torch.bfloat16
    elif dtype_name == "fp16":
        dtype = torch.float16
    else:
        dtype = torch.float32

    return device, dtype


class LoraTrainer:
    """Fine-tunes a causal LLM with LoRA using completion-only cross-entropy loss."""

    def __init__(self, config: NxtConfig) -> None:
        self.config = config

    def train(
        self,
        bundle: DatasetBundle,
        output_dir: Path,
        *,
        resume_adapter_dir: Path | None = None,
    ) -> TrainingResult:
        if not bundle.train:
            raise ValueError("Cannot train on an empty training dataset.")

        torch, transformers, peft = _require_train_deps()
        device, dtype = resolve_device_and_dtype(self.config)

        output_dir.mkdir(parents=True, exist_ok=True)
        base_model_name = self.config.model.base_model

        tokenizer = transformers.AutoTokenizer.from_pretrained(base_model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = transformers.AutoModelForCausalLM.from_pretrained(
            base_model_name,
            dtype=dtype,
        )
        model.config.use_cache = False

        resumed_from: str | None = None
        if resume_adapter_dir is not None and resume_adapter_dir.exists():
            model = peft.PeftModel.from_pretrained(
                model,
                str(resume_adapter_dir),
                is_trainable=True,
            )
            resumed_from = str(resume_adapter_dir)
        else:
            lora_cfg = peft.LoraConfig(
                r=self.config.lora.r,
                lora_alpha=self.config.lora.alpha,
                lora_dropout=self.config.lora.dropout,
                target_modules=self.config.lora.target_modules,
                bias="none",
                task_type=peft.TaskType.CAUSAL_LM,
            )
            model = peft.get_peft_model(model, lora_cfg)

        train_ds = _TokenizedShellDataset(
            bundle.train,
            tokenizer=tokenizer,
            max_length=self.config.model.max_seq_length,
        )
        eval_ds = (
            _TokenizedShellDataset(
                bundle.val,
                tokenizer=tokenizer,
                max_length=self.config.model.max_seq_length,
            )
            if bundle.val
            else None
        )

        use_bf16 = device == "cuda" and dtype == torch.bfloat16
        use_fp16 = device == "cuda" and dtype == torch.float16

        effective_batch = max(
            1,
            self.config.training.batch_size * self.config.training.gradient_accumulation_steps,
        )
        steps_per_epoch = max(1, math.ceil(len(train_ds) / effective_batch))
        total_steps = steps_per_epoch * self.config.training.epochs
        warmup_steps = int(round(total_steps * self.config.training.warmup_ratio))

        args = transformers.TrainingArguments(
            output_dir=str(output_dir / "checkpoints"),
            num_train_epochs=self.config.training.epochs,
            per_device_train_batch_size=self.config.training.batch_size,
            per_device_eval_batch_size=self.config.training.batch_size,
            gradient_accumulation_steps=self.config.training.gradient_accumulation_steps,
            learning_rate=self.config.training.learning_rate,
            warmup_steps=warmup_steps,
            weight_decay=self.config.training.weight_decay,
            logging_steps=self.config.training.logging_steps,
            save_strategy="no",
            eval_strategy="epoch" if eval_ds is not None else "no",
            bf16=use_bf16,
            fp16=use_fp16,
            use_cpu=(device == "cpu"),
            report_to="none",
            remove_unused_columns=False,
            seed=self.config.dataset.seed,
        )

        collator = _PadCollator(pad_token_id=tokenizer.pad_token_id)
        trainer = transformers.Trainer(
            model=model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            data_collator=collator,
        )

        train_output = trainer.train()
        adapter_dir = output_dir / "adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))

        result = TrainingResult(
            adapter_dir=adapter_dir,
            base_model=base_model_name,
            train_samples=len(bundle.train),
            val_samples=len(bundle.val),
            train_loss=float(train_output.training_loss)
            if train_output.training_loss is not None
            else None,
            resumed_from=resumed_from,
        )
        with (output_dir / "train_result.json").open("w", encoding="utf-8") as fh:
            json.dump(result.to_dict(), fh, indent=2)
        return result


class _TokenizedShellDataset:
    """Tokenizes prompt + completion and masks prompt tokens (-100) from loss."""

    def __init__(
        self,
        samples: list[TrainingSample],
        *,
        tokenizer: Any,
        max_length: int,
    ) -> None:
        self.items: list[dict[str, list[int]]] = []
        eos_id = tokenizer.eos_token_id

        for sample in samples:
            prompt_ids = tokenizer.encode(sample.prompt, add_special_tokens=True)
            completion_ids = tokenizer.encode(sample.completion + "\n", add_special_tokens=False)
            if eos_id is not None:
                completion_ids = completion_ids + [eos_id]

            input_ids = prompt_ids + completion_ids
            labels = [-100] * len(prompt_ids) + completion_ids

            if len(input_ids) > max_length:
                overflow = len(input_ids) - max_length
                input_ids = input_ids[overflow:]
                labels = labels[overflow:]

            self.items.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": [1] * len(input_ids),
                    "labels": labels,
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.items[idx]


class _PadCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, Any]:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        batch_input_ids = []
        batch_attention = []
        batch_labels = []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            batch_attention.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }
