import mlx.core as mx

from tinychat.config import ModelConfig
from tinychat.model import TinyTransformer, count_params


def _tiny_cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=32,
        d_model=32,
        n_heads=4,
        n_layers=2,
        mlp_hidden=64,
        max_seq_len=16,
        dtype="float32",
    )


def test_forward_shape():
    cfg = _tiny_cfg()
    model = TinyTransformer(cfg)
    model.set_dtype(mx.float32)

    B, T = 2, 8
    x = mx.zeros((B, T), dtype=mx.int32)
    logits = model(x)

    assert logits.shape == (B, T, cfg.vocab_size)
    assert logits.dtype == mx.float32


def test_causal_property():
    """Changing the last token should not change logits at earlier positions."""
    cfg = _tiny_cfg()
    model = TinyTransformer(cfg)
    model.set_dtype(mx.float32)

    T = 6
    a = mx.array([[1, 2, 3, 4, 5, 6]], dtype=mx.int32)
    b = mx.array([[1, 2, 3, 4, 5, 9]], dtype=mx.int32)

    la = model(a)
    lb = model(b)
    mx.eval(la, lb)

    # All positions EXCEPT the last should match bit-for-bit (causal mask).
    diff = mx.abs(la[:, :-1, :] - lb[:, :-1, :]).max().item()
    assert diff < 1e-5, f"causal mask leaked; max abs diff={diff}"


def test_param_count_is_small():
    cfg = _tiny_cfg()
    model = TinyTransformer(cfg)
    n = count_params(model)
    assert 10_000 < n < 200_000, f"unexpected param count: {n}"
