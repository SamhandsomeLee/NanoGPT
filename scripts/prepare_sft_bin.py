#!/usr/bin/env python3
"""PT-C: tokenize conversations, apply loss mask, pack to .bin for SFT."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parent / "_path.py"))

import numpy as np
import tiktoken
from tqdm import tqdm

from src.chat_template import IGNORE_LABEL, TOK_EOT, build_example

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONVERTED_DIR = PROJECT_ROOT / "data" / "sft" / "converted"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tokenize SFT conversations to packed .bin files.")
    p.add_argument(
        "--mode",
        choices=("chat_only", "full"),
        default="chat_only",
        help="chat_only for PT-D1; full mixes chat + tools",
    )
    p.add_argument("--converted-dir", type=Path, default=CONVERTED_DIR)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--block-size", type=int, default=1024)
    p.add_argument("--mix-ratio", type=float, default=0.75, help="chat fraction in full mode")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-samples", type=int, default=0, help="debug cap per split (0=all)")
    return p.parse_args()


def load_conversations(path: Path, *, max_samples: int = 0) -> list[list[dict]]:
    out: list[list[dict]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            conv = row.get("conversation")
            if conv:
                out.append(conv)
            if max_samples and len(out) >= max_samples:
                break
    return out


def mix_conversations(
    chat: list[list[dict]],
    tools: list[list[dict]],
    *,
    mix_ratio: float,
    seed: int,
) -> list[list[dict]]:
    rng = random.Random(seed)
    n_chat = int(round(len(chat) * mix_ratio))
    n_tools = len(chat) + len(tools) - n_chat
    n_tools = min(n_tools, len(tools))
    n_chat = min(n_chat, len(chat))
    picked_chat = rng.sample(chat, n_chat) if n_chat < len(chat) else list(chat)
    picked_tools = rng.sample(tools, n_tools) if n_tools < len(tools) else list(tools)
    merged = picked_chat + picked_tools
    rng.shuffle(merged)
    return merged


def encode_all(
    conversations: list[list[dict]],
    enc: tiktoken.Encoding,
    *,
    block_size: int,
) -> tuple[list[int], list[int], dict[str, int]]:
    tokens: list[int] = []
    labels: list[int] = []
    stats = {"encoded": 0, "dropped_long": 0, "packed_chunks": 0}

    buffer_ids: list[int] = []
    buffer_labels: list[int] = []

    def flush() -> None:
        nonlocal buffer_ids, buffer_labels
        if not buffer_ids:
            return
        if len(buffer_ids) < block_size:
            pad = block_size - len(buffer_ids)
            buffer_ids.extend([TOK_EOT] * pad)
            buffer_labels.extend([IGNORE_LABEL] * pad)
        elif len(buffer_ids) > block_size:
            buffer_ids = buffer_ids[:block_size]
            buffer_labels = buffer_labels[:block_size]
        tokens.extend(buffer_ids)
        labels.extend(buffer_labels)
        stats["packed_chunks"] += 1
        buffer_ids = []
        buffer_labels = []

    for conv in conversations:
        ids, labs = build_example(conv, enc)
        stats["encoded"] += 1
        if len(ids) > block_size:
            stats["dropped_long"] += 1
            continue
        if len(buffer_ids) + len(ids) > block_size:
            flush()
        buffer_ids.extend(ids)
        buffer_labels.extend(labs)
    flush()
    return tokens, labels, stats


def write_bins(
    out_dir: Path,
    split: str,
    tokens: list[int],
    labels: list[int],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / f"{split}.tokens.bin"
    lab_path = out_dir / f"{split}.labels.bin"
    np.asarray(tokens, dtype=np.uint16).tofile(tok_path)
    np.asarray(labels, dtype=np.int32).tofile(lab_path)
    print(
        f"  {split}: tokens={len(tokens):,} chunks={len(tokens)//1024 if tokens else 0} "
        f"-> {tok_path.name}, {lab_path.name}"
    )


def main() -> None:
    args = parse_args()
    converted = args.converted_dir.resolve()
    out_dir = (args.output_dir or PROJECT_ROOT / "data" / "sft" / args.mode).resolve()
    enc = tiktoken.get_encoding("gpt2")

    chat_train = load_conversations(converted / "chat_train.jsonl", max_samples=args.max_samples)
    chat_val = load_conversations(converted / "chat_val.jsonl", max_samples=args.max_samples // 20 or 0)
    tools_train: list[list[dict]] = []
    tools_val: list[list[dict]] = []
    if args.mode == "full":
        tools_train = load_conversations(converted / "tools_train.jsonl", max_samples=args.max_samples)
        tools_val = load_conversations(converted / "tools_val.jsonl", max_samples=args.max_samples // 20 or 0)
        train_convs = mix_conversations(
            chat_train, tools_train, mix_ratio=args.mix_ratio, seed=args.seed
        )
        val_convs = mix_conversations(
            chat_val, tools_val, mix_ratio=args.mix_ratio, seed=args.seed + 1
        )
    else:
        train_convs = chat_train
        val_convs = chat_val

    print(f"mode={args.mode} train={len(train_convs)} val={len(val_convs)} block={args.block_size}")

    for split, convs in ("train", train_convs), ("val", val_convs):
        print(f"encoding {split}…")
        tokens, labels, stats = encode_all(convs, enc, block_size=args.block_size)
        print(f"  stats: {stats}")
        if len(tokens) % args.block_size != 0:
            raise RuntimeError("packed length not divisible by block_size")
        write_bins(out_dir, split, tokens, labels)

    meta = {
        "mode": args.mode,
        "block_size": args.block_size,
        "train_conversations": len(train_convs),
        "val_conversations": len(val_convs),
        "mix_ratio": args.mix_ratio if args.mode == "full" else 1.0,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"meta -> {out_dir / 'meta.json'}")


if __name__ == "__main__":
    main()
