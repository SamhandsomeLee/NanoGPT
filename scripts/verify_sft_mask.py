#!/usr/bin/env python3
"""PT-C gate: verify SFT loss mask on converted conversations or packed bins."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
import runpy
import sys

runpy.run_path(str(Path(__file__).resolve().parent / "_path.py"))

import tiktoken

from src.chat_template import (
    IGNORE_LABEL,
    TOK_ASSISTANT,
    TOK_TOOL_RESULT,
    TOK_USER,
    build_example,
    decode_assistant_labels,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONVERTED_DIR = PROJECT_ROOT / "data" / "sft" / "converted"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Verify SFT loss masking.")
    p.add_argument(
        "--input",
        type=Path,
        default=CONVERTED_DIR / "chat_train.jsonl",
        help="conversation JSONL (default: chat_train.jsonl)",
    )
    p.add_argument("--n-samples", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--require-tool-call", action="store_true")
    return p.parse_args()


def load_lines(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def verify_one(conversation: list[dict], enc: tiktoken.Encoding) -> list[str]:
    errors: list[str] = []
    ids, labels = build_example(conversation, enc)
    decoded = decode_assistant_labels(ids, labels, enc)

    if TOK_USER in [ids[i] for i, y in enumerate(labels) if y != IGNORE_LABEL]:
        errors.append("user role token present in loss")
    if any(ids[i] == TOK_ASSISTANT for i, y in enumerate(labels) if y != IGNORE_LABEL):
        errors.append("assistant role token present in loss")

    tr_positions = [i for i, t in enumerate(ids) if t == TOK_TOOL_RESULT]
    for pos in tr_positions:
        if labels[pos] != IGNORE_LABEL:
            errors.append("tool_result role token not masked")

    for turn in conversation:
        if turn["role"] == "tool_result":
            snippet = (turn.get("content") or "")[:40]
            if snippet and snippet in decoded:
                errors.append(f"tool_result content leaked: {snippet!r}")

    for user_turn in (t["content"] for t in conversation if t["role"] == "user"):
        if user_turn and user_turn[:40] in decoded:
            errors.append(f"user content leaked: {user_turn[:40]!r}")

    if conversation[-1]["role"] != "assistant":
        errors.append("conversation does not end with assistant")

    if not decoded.strip():
        errors.append("empty assistant loss decode")

    return errors


def main() -> None:
    args = parse_args()
    path = args.input.resolve()
    enc = tiktoken.get_encoding("gpt2")
    rows = load_lines(path)
    rng = random.Random(args.seed)
    picks = rows if len(rows) <= args.n_samples else rng.sample(rows, args.n_samples)

    tool_hits = 0
    failures = 0
    print(f"verify {path.name}: {len(picks)} samples")
    for i, row in enumerate(picks):
        conv = row["conversation"]
        errors = verify_one(conv, enc)
        ids, labels = build_example(conv, enc)
        decoded = decode_assistant_labels(ids, labels, enc)
        has_tool = any(t.get("tool_call") for t in conv)
        if has_tool:
            tool_hits += 1
        print(f"\n--- sample {i} ({'tool' if has_tool else 'chat'}) ---")
        print(decoded[:400])
        if errors:
            failures += 1
            for e in errors:
                print(f"  ERROR: {e}")

    if args.require_tool_call and tool_hits == 0:
        print("ERROR: no tool_call samples in pick", file=sys.stderr)
        raise SystemExit(1)
    if failures:
        print(f"\nFAIL: {failures}/{len(picks)} samples", file=sys.stderr)
        raise SystemExit(1)
    print(f"\nOK: {len(picks)} samples passed")


if __name__ == "__main__":
    main()
