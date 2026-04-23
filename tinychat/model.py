from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from .config import ModelConfig
from .kv_cache import KVCache


def _dtype_from_str(name: str) -> mx.Dtype:
    return {"bfloat16": mx.bfloat16, "float16": mx.float16, "float32": mx.float32}[name]


def _causal_mask(T: int, dtype: mx.Dtype) -> mx.array:
    m = mx.full((T, T), -1e4).astype(dtype)
    return mx.triu(m, k=1)


class SelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.scale = self.head_dim ** -0.5
        self.wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=cfg.rope_base)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None,
        cache: KVCache | None,
        layer_idx: int,
    ) -> mx.array:
        B, T, C = x.shape
        H, D = self.n_heads, self.head_dim

        q = self.wq(x).reshape(B, T, H, D).transpose(0, 2, 1, 3)
        k = self.wk(x).reshape(B, T, H, D).transpose(0, 2, 1, 3)
        v = self.wv(x).reshape(B, T, H, D).transpose(0, 2, 1, 3)

        offset = cache.offset if cache is not None else 0
        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)

        if cache is not None:
            k, v = cache.update(k, v, layer_idx)

        scores = (q @ k.transpose(0, 1, 3, 2)) * self.scale
        if mask is not None:
            scores = scores + mask
        # Promote softmax to fp32 for numerical stability under bf16.
        weights = mx.softmax(scores.astype(mx.float32), axis=-1).astype(x.dtype)
        out = weights @ v
        out = out.transpose(0, 2, 1, 3).reshape(B, T, C)
        return self.wo(out)


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.mlp_hidden, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.mlp_hidden, bias=False)
        self.w_down = nn.Linear(cfg.mlp_hidden, cfg.d_model, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w_down(nn.silu(self.w_gate(x)) * self.w_up(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.d_model)
        self.attn = SelfAttention(cfg)
        self.norm2 = nn.RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None,
        cache: KVCache | None,
        layer_idx: int,
    ) -> mx.array:
        x = x + self.attn(self.norm1(x), mask, cache, layer_idx)
        x = x + self.mlp(self.norm2(x))
        return x


class TinyTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = [Block(cfg) for _ in range(cfg.n_layers)]
        self.norm = nn.RMSNorm(cfg.d_model)

    def __call__(self, idx: mx.array, cache: KVCache | None = None) -> mx.array:
        B, T = idx.shape
        x = self.tok_embed(idx)
        mask = _causal_mask(T, x.dtype) if T > 1 else None
        for i, blk in enumerate(self.blocks):
            x = blk(x, mask, cache, i)
        x = self.norm(x)
        # Tied unembedding. ``as_linear`` works for both Embedding and the
        # quantized variant produced by ``nn.quantize``.
        logits = self.tok_embed.as_linear(x)
        if cache is not None:
            cache.advance(T)
        return logits

def count_params(model: nn.Module) -> int:
    """Recursively count all leaf array parameters."""

    def _walk(obj) -> int:
        if isinstance(obj, mx.array):
            return obj.size
        if isinstance(obj, dict):
            return sum(_walk(v) for v in obj.values())
        if isinstance(obj, (list, tuple)):
            return sum(_walk(v) for v in obj)
        return 0

    return _walk(model.parameters())
