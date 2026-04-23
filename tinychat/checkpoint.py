from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

from .config import ModelConfig
from .model import TinyTransformer, _dtype_from_str


def save(
    model: nn.Module,
    cfg: ModelConfig,
    path: str | Path,
    *,
    meta: dict | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(path), flat)
    sidecar = path.with_suffix(path.suffix + ".json")
    payload: dict = {"config": cfg.to_dict()}
    if meta:
        payload.update(meta)
    sidecar.write_text(json.dumps(payload, indent=2))


def load(path: str | Path) -> tuple[TinyTransformer, ModelConfig, dict]:
    path = Path(path)
    sidecar = path.with_suffix(path.suffix + ".json")
    payload = json.loads(sidecar.read_text())
    cfg = ModelConfig.from_dict(payload["config"])
    model = TinyTransformer(cfg)
    model.set_dtype(_dtype_from_str(cfg.dtype))
    quant = payload.get("quantization")
    if quant:
        nn.quantize(model, group_size=quant["group_size"], bits=quant["bits"])
    weights = list(mx.load(str(path)).items())
    model.update(tree_unflatten(weights))
    mx.eval(model.parameters())
    return model, cfg, payload
