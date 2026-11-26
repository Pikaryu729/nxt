"""Training and adapter registry components."""

from nxt.training.registry import AdapterRecord, ModelRegistry
from nxt.training.trainer import LoraTrainer, TrainingResult

__all__ = ["AdapterRecord", "LoraTrainer", "ModelRegistry", "TrainingResult"]
