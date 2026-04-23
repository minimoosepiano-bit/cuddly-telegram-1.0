import mlx.core as mx

from tinychat.config import ModelConfig
from tinychat.kv_cache import KVCache
from tinychat.model import TinyTransformer


def test_kv_cache_matches_uncached():
    """Generating one token at a time with a KV cache must produce the same
    logits as running the whole sequence in one shot."""
    cfg = ModelConfig(
        vocab_size=32,
        d_model=32,
        n_heads=4,
        n_layers=2,
        mlp_hidden=64,
        max_seq_len=16,
        dtype="float32",
    )
    model = TinyTransformer(cfg)
    model.set_dtype(mx.float32)
    model.eval()

    ids = mx.array([[1, 5, 2, 9, 3, 7, 4, 0]], dtype=mx.int32)
    full_logits = model(ids)

    cache = KVCache(cfg.n_layers)
    step_logits = []
    for t in range(ids.shape[1]):
        tok = ids[:, t : t + 1]
        l = model(tok, cache=cache)
        step_logits.append(l)
    stepped = mx.concatenate(step_logits, axis=1)

    mx.eval(full_logits, stepped)
    diff = mx.abs(full_logits - stepped).max().item()
    assert diff < 1e-4, f"cached vs uncached logits diverge (max |Δ|={diff})"


def test_kv_cache_prefill_then_decode():
    """Prefilling a prompt then decoding one token matches a single full pass."""
    cfg = ModelConfig(
        vocab_size=32,
        d_model=32,
        n_heads=4,
        n_layers=2,
        mlp_hidden=64,
        max_seq_len=16,
        dtype="float32",
    )
    model = TinyTransformer(cfg)
    model.set_dtype(mx.float32)
    model.eval()

    full = mx.array([[3, 1, 4, 1, 5, 9, 2]], dtype=mx.int32)
    full_logits = model(full)

    cache = KVCache(cfg.n_layers)
    _ = model(full[:, :-1], cache=cache)
    last = model(full[:, -1:], cache=cache)

    mx.eval(full_logits, last)
    diff = mx.abs(full_logits[:, -1:, :] - last).max().item()
    assert diff < 1e-4, f"prefill+decode diverges (max |Δ|={diff})"
