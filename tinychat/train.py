from __future__ import annotations

import argparse
import sys
import time
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from . import checkpoint
from .config import ModelConfig, TrainConfig
from .data import WindowBatcher, load_corpus, train_val_split
from .generate import generate
from .model import TinyTransformer, _dtype_from_str, count_params
from .tokenizer import CharTokenizer


def _loss_fn(model: TinyTransformer, x: mx.array, y: mx.array) -> mx.array:
    logits = model(x)
    return nn.losses.cross_entropy(logits, y, reduction="mean")


def _build_schedule(cfg: TrainConfig):
    """Cosine schedule with linear warmup, using MLX's built-in composable
    schedules so the LR is a function of ``optimizer.step`` and stays inside
    the compiled graph."""
    warmup = optim.linear_schedule(0.0, cfg.lr, cfg.warmup_steps)
    decay_steps = max(1, cfg.steps - cfg.warmup_steps)
    cosine = optim.cosine_decay(cfg.lr, decay_steps, cfg.min_lr)
    return optim.join_schedules([warmup, cosine], [cfg.warmup_steps])


def train(model_cfg: ModelConfig, train_cfg: TrainConfig) -> TinyTransformer:
    mx.random.seed(train_cfg.seed)

    tokens = load_corpus(train_cfg.data_path, model_cfg.vocab_size)
    train_toks, val_toks = train_val_split(tokens)
    train_batcher = WindowBatcher(train_toks, train_cfg.batch_size, train_cfg.seq_len, train_cfg.seed)
    val_batcher = WindowBatcher(val_toks, train_cfg.batch_size, train_cfg.seq_len, train_cfg.seed + 1)

    model = TinyTransformer(model_cfg)
    model.set_dtype(_dtype_from_str(model_cfg.dtype))
    mx.eval(model.parameters())
    print(f"model: {count_params(model) / 1e6:.2f}M params, dtype={model_cfg.dtype}")

    schedule = _build_schedule(train_cfg)
    optimizer = optim.AdamW(learning_rate=schedule, weight_decay=train_cfg.weight_decay)
    loss_and_grad = nn.value_and_grad(model, _loss_fn)

    state = [model.state, optimizer.state, mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(x: mx.array, y: mx.array) -> mx.array:
        loss, grads = loss_and_grad(model, x, y)
        if train_cfg.grad_clip > 0:
            grads, _ = optim.clip_grad_norm(grads, train_cfg.grad_clip)
        optimizer.update(model, grads)
        return loss

    tokenizer = CharTokenizer(model_cfg.vocab_size)
    out_dir = Path(train_cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "model.safetensors"

    window = []
    t0 = time.time()
    for s in range(1, train_cfg.steps + 1):
        x, y = train_batcher.batch()
        loss = step(x, y)
        mx.eval(state, loss)
        window.append(loss.item())
        if len(window) > 50:
            window.pop(0)

        if s % 50 == 0 or s == 1:
            tps = s * train_cfg.batch_size * train_cfg.seq_len / max(1e-9, time.time() - t0)
            print(
                f"step {s:>5}/{train_cfg.steps}  loss={sum(window)/len(window):.4f}  "
                f"tok/s={tps:,.0f}"
            )

        if s % train_cfg.eval_every == 0:
            xv, yv = val_batcher.batch()
            vloss = _loss_fn(model, xv, yv)
            mx.eval(vloss)
            print(f"  val loss={vloss.item():.4f}")

        if s % train_cfg.sample_every == 0:
            model.eval()
            text = generate(
                model, tokenizer,
                "Once upon a time",
                max_new_tokens=160, temperature=0.8, top_p=0.95,
            )
            print(f"  sample: {('Once upon a time' + text)[:200]!r}")
            model.train()

        if s % train_cfg.checkpoint_every == 0:
            checkpoint.save(model, model_cfg, ckpt_path)

    checkpoint.save(model, model_cfg, ckpt_path)
    print(f"saved {ckpt_path}")
    return model


def _parse_args(argv: list[str] | None = None) -> tuple[ModelConfig, TrainConfig]:
    ap = argparse.ArgumentParser(description="Train the tiny MLX chatbot.")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--data", default="data/tinystories.txt")
    ap.add_argument("--out", default="weights")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--mlp", type=int, default=512)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    model_cfg = ModelConfig(
        d_model=args.d_model,
        n_heads=args.heads,
        n_layers=args.layers,
        mlp_hidden=args.mlp,
        max_seq_len=args.ctx,
        dtype=args.dtype,
    )
    train_cfg = TrainConfig(
        steps=args.steps,
        batch_size=args.batch,
        seq_len=args.seq,
        lr=args.lr,
        warmup_steps=args.warmup,
        data_path=args.data,
        out_dir=args.out,
        seed=args.seed,
    )
    return model_cfg, train_cfg


def main(argv: list[str] | None = None) -> int:
    model_cfg, train_cfg = _parse_args(argv)
    train(model_cfg, train_cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
