from __future__ import annotations

from typing import Iterable, Iterator

import mlx.core as mx

from .kv_cache import KVCache
from .model import TinyTransformer
from .sampling import sample
from .tokenizer import CharTokenizer


def _contains_stop(buf: str, stops: tuple[str, ...]) -> str | None:
    for s in stops:
        if s and s in buf:
            return s
    return None


def generate_stream(
    model: TinyTransformer,
    tokenizer: CharTokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 256,
    temperature: float = 0.8,
    top_k: int = 0,
    top_p: float = 0.95,
    stop: Iterable[str] = (),
    use_cache: bool = True,
    seed: int | None = None,
) -> Iterator[str]:
    """Yield decoded characters one at a time.

    When ``use_cache`` is True the model sees only the last token per step;
    otherwise the full running context is fed each step (slow, used for
    benchmarking and for exercising the uncached code path in tests).
    """
    model.eval()
    stops = tuple(stop)
    key = mx.random.key(seed) if seed is not None else None

    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        prompt_ids = [CharTokenizer.UNK_ID]

    ids = list(prompt_ids)
    cache = KVCache(model.cfg.n_layers) if use_cache else None

    # Prefill.
    x = mx.array([ids], dtype=mx.int32)
    logits = model(x, cache=cache)
    mx.eval(logits)
    produced = ""

    for _ in range(max_new_tokens):
        last_logits = logits[:, -1, :]
        if key is not None:
            key, sub = mx.random.split(key)
        else:
            sub = None
        tok = sample(
            last_logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            key=sub,
        )
        mx.eval(tok)
        tid = int(tok.item())
        ids.append(tid)
        ch = tokenizer.decode([tid])
        produced += ch
        yield ch
        if _contains_stop(produced, stops):
            break
        if use_cache:
            next_x = mx.array([[tid]], dtype=mx.int32)
            logits = model(next_x, cache=cache)
        else:
            # Re-feed the full context (slow path; bounded by seq len).
            ctx = ids[-model.cfg.max_seq_len :]
            logits = model(mx.array([ctx], dtype=mx.int32), cache=None)


def generate(
    model: TinyTransformer,
    tokenizer: CharTokenizer,
    prompt: str,
    **kwargs,
) -> str:
    return "".join(generate_stream(model, tokenizer, prompt, **kwargs))
