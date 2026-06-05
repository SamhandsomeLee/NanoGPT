#!/usr/bin/env python3
"""Stage 3: random memmap slices -> tiktoken decode for visual sanity check."""
from __future__ import annotations

import argparse
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parent / "_path.py"))

import numpy as np
import tiktoken

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = PROJECT_ROOT / "data"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Decode random token slices from train/val .bin files.")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--samples", type=int, default=3, help="random slices per split")
    p.add_argument("--chunk-len", type=int, default=512, help="tokens per decode sample")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--preview-chars", type=int, default=600, help="max chars printed per sample")
    return p.parse_args()


def decode_sample(
    mm: np.memmap,
    n: int,
    chunk_len: int,
    rng: np.random.Generator,
    enc: tiktoken.Encoding,
    preview_chars: int,
) -> tuple[int, str]:
    start = int(rng.integers(0, n - chunk_len))
    tokens = mm[start : start + chunk_len].astype(np.int64).tolist()
    text = enc.decode(tokens)
    preview = text[:preview_chars]
    if len(text) > preview_chars:
        preview += "..."
    return start, preview


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    enc = tiktoken.get_encoding("gpt2")
    rng = np.random.default_rng(args.seed)

    for split in ("train", "val"):
        path = data_dir / f"{split}.bin"
        if not path.exists():
            raise FileNotFoundError(f"missing {path}")

        n = path.stat().st_size // 2
        if n < args.chunk_len:
            raise ValueError(f"{split}.bin has only {n} tokens; need >= {args.chunk_len}")

        mm = np.memmap(path, dtype=np.uint16, mode="r")
        print(f"\n{'=' * 72}")
        print(f"{split}.bin  tokens={n:,}  samples={args.samples}  chunk_len={args.chunk_len}")
        print("=" * 72)

        for i in range(args.samples):
            offset, preview = decode_sample(mm, n, args.chunk_len, rng, enc, args.preview_chars)
            print(f"\n--- sample {i + 1}/{args.samples}  offset={offset:,} ---\n")
            print(preview)

    print("\nOK: verify_data_decode")


if __name__ == "__main__":
    main()
