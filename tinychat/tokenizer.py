from __future__ import annotations

from typing import Iterable


class CharTokenizer:
    """Minimal fixed-vocab byte tokenizer.

    Characters outside the ASCII range are mapped to a single <unk> id so the
    vocab stays at a compact 128 entries while still round-tripping most
    English text produced by TinyStories.
    """

    UNK_ID = 0  # null byte doubles as unknown

    def __init__(self, vocab_size: int = 128) -> None:
        if vocab_size < 2 or vocab_size > 256:
            raise ValueError("vocab_size must be in [2, 256]")
        self.vocab_size = vocab_size

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        cap = self.vocab_size
        for ch in text:
            b = ord(ch)
            out.append(b if b < cap else self.UNK_ID)
        return out

    def decode(self, ids: Iterable[int]) -> str:
        cap = self.vocab_size
        return "".join(chr(i) if 0 <= i < cap else "?" for i in ids)
