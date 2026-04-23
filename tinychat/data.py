from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np


def load_corpus(path: str | Path, vocab_size: int = 128) -> np.ndarray:
    """Load a text corpus as a 1D uint8 array of token ids (char-level)."""
    raw = Path(path).read_bytes()
    arr = np.frombuffer(raw, dtype=np.uint8).copy()
    arr[arr >= vocab_size] = 0  # map out-of-vocab to <unk>=0
    return arr


def train_val_split(tokens: np.ndarray, val_frac: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    n_val = max(4096, int(len(tokens) * val_frac))
    return tokens[:-n_val], tokens[-n_val:]


class WindowBatcher:
    """Draws random (B, T+1) windows and splits them into inputs / targets."""

    def __init__(self, tokens: np.ndarray, batch_size: int, seq_len: int, seed: int = 0) -> None:
        if len(tokens) < seq_len + 2:
            raise ValueError("corpus is too small for the requested seq_len")
        self.tokens = tokens
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.rng = np.random.default_rng(seed)

    def batch(self) -> tuple[mx.array, mx.array]:
        N = len(self.tokens) - self.seq_len - 1
        starts = self.rng.integers(0, N, size=self.batch_size)
        idx = np.stack([self.tokens[s : s + self.seq_len + 1] for s in starts]).astype(np.int32)
        x = mx.array(idx[:, :-1])
        y = mx.array(idx[:, 1:])
        return x, y
