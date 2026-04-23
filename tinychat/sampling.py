from __future__ import annotations

import mlx.core as mx


def sample(
    logits: mx.array,
    *,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    key: mx.array | None = None,
) -> mx.array:
    """Sample a single token id from a ``(B, vocab)`` logits tensor.

    ``temperature == 0`` is greedy/argmax. ``top_k > 0`` restricts the candidate
    set to the k most likely tokens. ``top_p < 1`` applies nucleus sampling
    after the top-k filter.
    """
    if temperature <= 0.0:
        return mx.argmax(logits, axis=-1)

    logits = logits / temperature

    if top_k and top_k > 0 and top_k < logits.shape[-1]:
        # Keep only the top-k logits, mask the rest.
        sorted_logits = mx.sort(logits, axis=-1)
        threshold = sorted_logits[..., -top_k][..., None]
        logits = mx.where(logits < threshold, mx.array(-1e9, dtype=logits.dtype), logits)

    if top_p and top_p < 1.0:
        order = mx.argsort(-logits, axis=-1)
        sorted_logits = mx.take_along_axis(logits, order, axis=-1)
        probs = mx.softmax(sorted_logits.astype(mx.float32), axis=-1)
        cum = mx.cumsum(probs, axis=-1)
        # Mask sorted tokens whose cumulative prob exceeds p (but always keep
        # the top-1 by shifting the cutoff right by one position).
        keep = cum - probs <= top_p
        masked_sorted = mx.where(keep, sorted_logits, mx.array(-1e9, dtype=logits.dtype))
        # Unsort.
        inv = mx.argsort(order, axis=-1)
        logits = mx.take_along_axis(masked_sorted, inv, axis=-1)

    return mx.random.categorical(logits, axis=-1, key=key)
