from __future__ import annotations

import argparse
import sys

import mlx.core as mx

from . import checkpoint
from .generate import generate_stream
from .tokenizer import CharTokenizer

CHAT_TEMPLATE = "User: {user}\nAssistant:"
STOP_STRINGS = ("\nUser:", "\n\nUser:")


def _prompt_from(history: list[tuple[str, str]], user_msg: str) -> str:
    parts = []
    for u, a in history:
        parts.append(f"User: {u}\nAssistant:{a}")
    parts.append(CHAT_TEMPLATE.format(user=user_msg))
    return "\n".join(parts)


def repl(checkpoint_path: str, **gen_kwargs) -> None:
    model, cfg, _ = checkpoint.load(checkpoint_path)
    tokenizer = CharTokenizer(cfg.vocab_size)
    model.eval()

    print(f"tinychat ready (ctx={cfg.max_seq_len}, dtype={cfg.dtype}).")
    print("Type a message, or /reset to clear history, /quit to exit.\n")

    history: list[tuple[str, str]] = []
    while True:
        try:
            user = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not user:
            continue
        if user in ("/quit", "/exit"):
            return
        if user == "/reset":
            history = []
            print("(history cleared)")
            continue

        prompt = _prompt_from(history, user)
        # Truncate to fit context (leave room for the reply).
        max_ctx = cfg.max_seq_len - gen_kwargs.get("max_new_tokens", 128)
        if max_ctx > 0 and len(prompt) > max_ctx:
            prompt = prompt[-max_ctx:]

        print("Bot:", end="", flush=True)
        buf = []
        for ch in generate_stream(
            model, tokenizer, prompt,
            stop=STOP_STRINGS,
            **gen_kwargs,
        ):
            buf.append(ch)
            print(ch, end="", flush=True)
        print()
        reply = "".join(buf)
        for s in STOP_STRINGS:
            i = reply.find(s)
            if i != -1:
                reply = reply[:i]
        history.append((user, reply))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Interactive tinychat REPL.")
    ap.add_argument("--ckpt", default="weights/model.safetensors")
    ap.add_argument("--quantized", default=None,
                    help="path to a quantized checkpoint, shorthand for --ckpt")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args(argv)

    ckpt = args.quantized or args.ckpt
    repl(
        ckpt,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
