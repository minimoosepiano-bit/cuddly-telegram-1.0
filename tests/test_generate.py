import mlx.core as mx

from tinychat.config import ModelConfig
from tinychat.generate import generate
from tinychat.model import TinyTransformer
from tinychat.sampling import sample
from tinychat.tokenizer import CharTokenizer


def test_greedy_sampling_is_deterministic():
    logits = mx.array([[1.0, 5.0, 3.0, 2.0], [0.1, 0.1, 0.1, 9.0]])
    a = sample(logits, temperature=0.0)
    b = sample(logits, temperature=0.0)
    assert a.tolist() == b.tolist() == [1, 3]


def test_greedy_generation_with_cache_matches_no_cache():
    cfg = ModelConfig(
        vocab_size=32,
        d_model=32,
        n_heads=4,
        n_layers=2,
        mlp_hidden=64,
        max_seq_len=24,
        dtype="float32",
    )
    model = TinyTransformer(cfg)
    model.set_dtype(mx.float32)
    model.eval()
    tok = CharTokenizer(cfg.vocab_size)

    prompt = "abc"
    out_cached = generate(model, tok, prompt, max_new_tokens=10, temperature=0.0, use_cache=True)
    out_uncached = generate(model, tok, prompt, max_new_tokens=10, temperature=0.0, use_cache=False)
    assert out_cached == out_uncached, (out_cached, out_uncached)


def test_generate_produces_some_output():
    cfg = ModelConfig(
        vocab_size=32,
        d_model=32,
        n_heads=4,
        n_layers=2,
        mlp_hidden=64,
        max_seq_len=24,
        dtype="float32",
    )
    model = TinyTransformer(cfg)
    model.set_dtype(mx.float32)
    model.eval()
    tok = CharTokenizer(cfg.vocab_size)

    out = generate(model, tok, "x", max_new_tokens=5, temperature=0.7, seed=42)
    assert len(out) >= 1
