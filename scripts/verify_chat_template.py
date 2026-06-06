#!/usr/bin/env python3
"""PT-A gate: special tokens, loss mask, and decode review for chat_template."""
from __future__ import annotations

import argparse
from pathlib import Path
import runpy
import sys

runpy.run_path(str(Path(__file__).resolve().parent / "_path.py"))

import tiktoken

from src.chat_template import (
    IGNORE_LABEL,
    SPECIAL,
    TOK_ASSISTANT,
    TOK_EOT,
    TOK_TOOL_CALL,
    TOK_TOOL_RESULT,
    TOK_USER,
    build_example,
    decode_assistant_labels,
    example_calculator_conversation,
    render_conversation,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Verify PT-A chat template and loss masking.")
    p.add_argument(
        "--write-review",
        type=Path,
        default=PROJECT_ROOT / "logs" / "pta_mask_review.txt",
        help="optional path to save decode review output",
    )
    return p.parse_args()


def assert_special_tokens() -> None:
    if len(SPECIAL) != 6:
        raise AssertionError(f"expected 6 special tokens, got {len(SPECIAL)}")
    expected = {
        "system": 50257,
        "user": 50258,
        "assistant": 50259,
        "tool_call": 50260,
        "tool_result": 50261,
        "eot": 50262,
    }
    if SPECIAL != expected:
        raise AssertionError(f"SPECIAL mismatch: {SPECIAL} vs {expected}")


def assert_mask_only_assistant(enc: tiktoken.Encoding) -> tuple[list[int], list[int]]:
    conversation = example_calculator_conversation()
    ids, labels = build_example(conversation, enc)

    loss_positions = [i for i, y in enumerate(labels) if y != IGNORE_LABEL]
    loss_ids = [ids[i] for i in loss_positions]

    # Must include both assistant segments and tool_call marker.
    if TOK_TOOL_CALL not in loss_ids:
        raise AssertionError("tool_call token must be included in loss")
    if any(ids[i] == TOK_ASSISTANT for i in loss_positions):
        raise AssertionError("assistant role token must stay masked")

    # Masked regions must not leak into loss decode.
    decoded = decode_assistant_labels(ids, labels, enc)
    for forbidden in ("What is 23", "Available tools", "<|user|>", "<|tool_result|>"):
        if forbidden in decoded:
            raise AssertionError(f"masked content leaked into loss decode: {forbidden!r}")

    if "<|tool_call|>" not in decoded:
        raise AssertionError("decoded loss must contain <|tool_call|>")
    if "calculator" not in decoded:
        raise AssertionError("decoded loss must contain tool call JSON")
    if "23 times 47 is 1081" not in decoded:
        raise AssertionError("decoded loss must contain final assistant reply")

    # Every loss label should match its input id (including eot / tool_call specials).
    for i in loss_positions:
        if labels[i] != ids[i]:
            raise AssertionError(
                f"loss label mismatch at {i}: label={labels[i]} id={ids[i]}"
            )

    # tool_result turn fully masked.
    tr_start = ids.index(TOK_TOOL_RESULT)
    tr_end = ids.index(TOK_EOT, tr_start) + 1
    if any(labels[i] != IGNORE_LABEL for i in range(tr_start, tr_end)):
        raise AssertionError("tool_result turn must be fully masked")

    # user/system role + body masked.
    for role_tok in (TOK_USER,):
        pos = ids.index(role_tok)
        if labels[pos] != IGNORE_LABEL:
            raise AssertionError(f"role token {role_tok} must be masked")

    return ids, labels


def main() -> None:
    args = parse_args()
    enc = tiktoken.get_encoding("gpt2")

    assert_special_tokens()
    ids, labels = assert_mask_only_assistant(enc)

    decoded_loss = decode_assistant_labels(ids, labels, enc)
    rendered = render_conversation(ids, enc)

    print("PT-A verify: OK")
    print(f"  special tokens: {len(SPECIAL)}")
    print(f"  sequence length: {len(ids)}")
    print(f"  loss tokens: {sum(1 for y in labels if y != IGNORE_LABEL)}")
    print("\n--- decode_assistant_labels ---")
    print(decoded_loss)
    print("\n--- render_conversation (first 500 chars) ---")
    print(rendered[:500])

    if args.write_review:
        args.write_review.parent.mkdir(parents=True, exist_ok=True)
        args.write_review.write_text(
            "decode_assistant_labels:\n"
            f"{decoded_loss}\n\n"
            "render_conversation:\n"
            f"{rendered}\n",
            encoding="utf-8",
        )
        print(f"\nwrote review to {args.write_review}")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print(f"PT-A verify: FAIL — {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
