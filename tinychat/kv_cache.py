from __future__ import annotations

import mlx.core as mx


class KVCache:
    """Per-layer key/value cache used during autoregressive generation.

    The cache holds keys and values with RoPE already applied, one (k, v) pair
    per layer, each shaped ``(B, H, seq, head_dim)``. ``offset`` tracks the
    number of positions already cached so new queries/keys can be rotated with
    the correct position index.
    """

    def __init__(self, n_layers: int) -> None:
        self.n_layers = n_layers
        self.k: list[mx.array | None] = [None] * n_layers
        self.v: list[mx.array | None] = [None] * n_layers
        self.offset: int = 0

    def update(self, k_new: mx.array, v_new: mx.array, layer_idx: int) -> tuple[mx.array, mx.array]:
        prev_k = self.k[layer_idx]
        if prev_k is None:
            k_all, v_all = k_new, v_new
        else:
            k_all = mx.concatenate([prev_k, k_new], axis=2)
            v_all = mx.concatenate([self.v[layer_idx], v_new], axis=2)
        self.k[layer_idx] = k_all
        self.v[layer_idx] = v_all
        return k_all, v_all

    def advance(self, n: int) -> None:
        self.offset += n

    def reset(self) -> None:
        self.k = [None] * self.n_layers
        self.v = [None] * self.n_layers
        self.offset = 0
