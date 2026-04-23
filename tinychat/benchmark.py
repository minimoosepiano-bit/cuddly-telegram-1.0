from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import mlx.core as mx

from . import checkpoint
from .generate import generate
from .quantize import quantize_checkpoint
from .tokenizer import CharTokenizer


def _peak_memory_mb() -> float | None:
    getter = getattr(getattr(mx, "metal", None), "get_peak_memory", None)
    if getter is None:
        return None
    try:
        return getter() / (1 << 20)
    except Exception:
        return None


def _reset_peak() -> None:
    reset = getattr(getattr(mx, "metal", None), "reset_peak_memory", None)
    if reset is not None:
        try:
            reset()
        except Exception:
            pass


def time_run(
    ckpt_path: str | Path,
    *,
    prompt: str,
    tokens: int,
    use_cache: bool,
    warmup: int = 16,
) -> tuple[float, float | None]:
    model, cfg, _ = checkpoint.load(ckpt_path)
    tokenizer = CharTokenizer(cfg.vocab_size)
    model.eval()

    # Warmup to pay for any first-run JIT / compile cost.
    generate(model, tokenizer, prompt, max_new_tokens=warmup, temperature=0.0, use_cache=use_cache)

    gc.collect()
    _reset_peak()

    t0 = time.time()
    generate(model, tokenizer, prompt, max_new_tokens=tokens, temperature=0.0, use_cache=use_cache)
    elapsed = time.time() - t0

    tps = tokens / elapsed
    peak = _peak_memory_mb()
    del model
    gc.collect()
    return tps, peak


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark generation speed across optimizations.")
    ap.add_argument("--ckpt", default="weights/model.safetensors")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--skip-quantize", action="store_true")
    args = ap.parse_args(argv)

    rows: list[tuple[str, float, float | None]] = []

    print(f"\nBenchmarking {args.tokens} tokens from prompt {args.prompt!r}\n")

    tps, peak = time_run(args.ckpt, prompt=args.prompt, tokens=args.tokens, use_cache=False)
    rows.append(("fp (no cache)", tps, peak))

    tps, peak = time_run(args.ckpt, prompt=args.prompt, tokens=args.tokens, use_cache=True)
    rows.append(("fp + KV cache", tps, peak))

    if not args.skip_quantize:
        q_path = Path("weights") / "model-int4.safetensors"
        if not q_path.exists():
            print("No int4 checkpoint found; quantizing now...")
            quantize_checkpoint(args.ckpt, q_path, bits=4)
        tps, peak = time_run(q_path, prompt=args.prompt, tokens=args.tokens, use_cache=True)
        rows.append(("int4 + KV cache", tps, peak))

    print()
    print(f"{'config':<22} {'tok/s':>10}  {'peak MB':>10}")
    print("-" * 46)
    baseline = rows[0][1]
    for name, tps, peak in rows:
        speedup = tps / baseline if baseline else 1.0
        peak_s = f"{peak:>10.1f}" if peak is not None else f"{'n/a':>10}"
        print(f"{name:<22} {tps:>10.1f}  {peak_s}   {speedup:4.2f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
