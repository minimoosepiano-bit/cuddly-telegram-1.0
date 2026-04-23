from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any


@dataclass
class ModelConfig:
    vocab_size: int = 128
    d_model: int = 192
    n_heads: int = 6
    n_layers: int = 4
    mlp_hidden: int = 512
    max_seq_len: int = 256
    rope_base: float = 10000.0
    dtype: str = "bfloat16"  # "bfloat16" | "float16" | "float32"

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModelConfig":
        return cls(**d)


@dataclass
class TrainConfig:
    steps: int = 3000
    batch_size: int = 32
    seq_len: int = 256
    lr: float = 3e-3
    min_lr: float = 3e-4
    warmup_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 250
    sample_every: int = 250
    checkpoint_every: int = 500
    seed: int = 0
    data_path: str = "data/tinystories.txt"
    out_dir: str = "weights"
