from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from . import checkpoint


def quantize_checkpoint(
    src: str | Path,
    dst: str | Path,
    *,
    bits: int = 4,
    group_size: int = 64,
) -> None:
    """Load an fp checkpoint, apply ``nn.quantize`` in-place, and save it."""
    model, cfg, _payload = checkpoint.load(src)

    def _should(_path, module):
        # Quantize Linear + Embedding layers; leave norms and RoPE alone.
        return isinstance(module, (nn.Linear, nn.Embedding))

    nn.quantize(model, group_size=group_size, bits=bits, class_predicate=_should)
    mx.eval(model.parameters())

    checkpoint.save(
        model, cfg, dst,
        meta={"quantization": {"bits": bits, "group_size": group_size}},
    )
    print(f"quantized -> {dst}  (bits={bits}, group_size={group_size})")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Post-training quantize a checkpoint.")
    ap.add_argument("--src", default="weights/model.safetensors")
    ap.add_argument("--dst", default=None, help="default: weights/model-int<bits>.safetensors")
    ap.add_argument("--bits", type=int, default=4, choices=[2, 3, 4, 6, 8])
    ap.add_argument("--group-size", type=int, default=64)
    args = ap.parse_args(argv)

    dst = args.dst or f"weights/model-int{args.bits}.safetensors"
    quantize_checkpoint(args.src, dst, bits=args.bits, group_size=args.group_size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
