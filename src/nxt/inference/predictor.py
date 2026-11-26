"""Local LLM predictor loading a base model plus an optional active LoRA adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from nxt.config import NxtConfig
from nxt.training.trainer import _require_train_deps, resolve_device_and_dtype


class ShellPredictor:
    """Generates next-shell-command candidates from formatted shell context."""

    def __init__(
        self,
        config: NxtConfig,
        *,
        adapter_dir: Path | None = None,
    ) -> None:
        self.config = config
        self.adapter_dir = adapter_dir
        self._model: Any = None
        self._tokenizer: Any = None
        self._device: str = "cpu"

    def load(self) -> None:
        if self._model is not None:
            return
        torch, transformers, peft = _require_train_deps()
        device, dtype = resolve_device_and_dtype(self.config)
        self._device = device

        tok_source = (
            str(self.adapter_dir)
            if self.adapter_dir is not None and self.adapter_dir.exists()
            else self.config.model.base_model
        )
        self._tokenizer = transformers.AutoTokenizer.from_pretrained(tok_source)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        model = transformers.AutoModelForCausalLM.from_pretrained(
            self.config.model.base_model,
            dtype=dtype,
        )
        if self.adapter_dir is not None and self.adapter_dir.exists():
            model = peft.PeftModel.from_pretrained(model, str(self.adapter_dir))
            model = model.merge_and_unload()

        model.to(device)
        model.eval()
        self._model = model

    def predict(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 48,
        num_candidates: int = 1,
    ) -> list[str]:
        """Predict one or more next-command candidates for a formatted prompt."""
        self.load()
        import torch

        inputs = self._tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.model.max_seq_length,
        ).to(self._device)

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_beams=max(1, num_candidates),
                num_return_sequences=max(1, num_candidates),
                do_sample=False,
                stop_strings=["\n"],
                tokenizer=self._tokenizer,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )

        prompt_len = inputs["input_ids"].shape[1]
        candidates: list[str] = []
        seen: set[str] = set()
        for seq in outputs:
            decoded = self._tokenizer.decode(seq[prompt_len:], skip_special_tokens=True)
            first_line = decoded.splitlines()[0].strip() if decoded.strip() else ""
            if first_line and first_line not in seen:
                seen.add(first_line)
                candidates.append(first_line)
        return candidates or [""]
