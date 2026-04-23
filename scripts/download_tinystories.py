"""Download a small TinyStories shard for local training.

Pulls the validation split (~20 MB) from the public HuggingFace mirror and
writes it to ``data/tinystories.txt``. Non-ASCII bytes are dropped so the
char-level tokenizer sees a clean stream.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import requests
from tqdm import tqdm

DEFAULT_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/"
    "resolve/main/TinyStories-valid.txt"
)


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as pbar:
            for chunk in r.iter_content(chunk_size=1 << 16):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
        tmp.rename(dest)


def sanitize(path: Path) -> None:
    raw = path.read_bytes()
    clean = bytes(b for b in raw if b < 128)
    path.write_bytes(clean)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--out", default="data/tinystories.txt")
    args = ap.parse_args(argv)

    dest = Path(args.out)
    if dest.exists():
        print(f"{dest} already exists, skipping download.")
    else:
        download(args.url, dest)

    print("Sanitizing to ASCII...")
    sanitize(dest)
    size_mb = os.path.getsize(dest) / (1 << 20)
    print(f"Wrote {dest} ({size_mb:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
