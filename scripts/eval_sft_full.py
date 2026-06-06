#!/usr/bin/env python3
"""PT-D2 validation: chat spot-check + tool-call format on full SFT ckpt."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import runpy
import sys

runpy.run_path(str(Path(__file__).resolve().parent / "_path.py"))

import torch
import torch.nn.functional as F
import tiktoken

from src.chat_template import (
    TOK_ASSISTANT,
    TOK_EOT,
    TOK_USER,
    build_prompt,
    render_conversation,
)
from src.ckpt import load_checkpoint
from src.config import GPTConfig
from src.model import GPT
from src.sft_convert import DEFAULT_SYSTEM

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CKPT = PROJECT_ROOT / "ckpt" / "sft_full"

CHAT_PROMPTS = [
    "What is 2+2?",
    "Say hello in one sentence.",
    "List three colors.",
]

TOOL_SYSTEM = (
    "You are a helpful assistant. Available tools:\n"
    "calculator(expression: str) -> number\n"
    "get_time() -> string"
)

TOOL_PROMPTS = [
    ("What is 23 * 47?", True),
    ("What time is it now?", True),
    ("Say hi without using any tools.", False),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PT-D2 full SFT validation.")
    p.add_argument("--ckpt", type=Path, default=None)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--max-new-tokens", type=int, default=180)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_model(ckpt: Path, device: torch.device) -> GPT:
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**(payload.get("config") or {}))
    model = GPT(cfg).to(device)
    load_checkpoint(ckpt, model=model, map_location=device)
    model.eval()
    return model


@torch.no_grad()
def generate_until_eot(
    model: GPT,
    prompt_ids: list[int],
    *,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
) -> list[int]:
    device = next(model.parameters()).device
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated: list[int] = []
    for _ in range(max_new_tokens):
        cond = idx if idx.size(1) <= model.cfg.block_size else idx[:, -model.cfg.block_size :]
        logits = model(cond)[:, -1, :] / max(temperature, 1e-6)
        if top_k > 0:
            k = min(top_k, logits.size(-1))
            thresh = torch.topk(logits, k).values[..., -1, None]
            logits = logits.masked_fill(logits < thresh, float("-inf"))
        probs = F.softmax(logits, dim=-1)
        next_id = int(torch.multinomial(probs, 1).item())
        generated.append(next_id)
        idx = torch.cat((idx, torch.tensor([[next_id]], device=device)), dim=1)
        if next_id == TOK_EOT:
            break
    return generated


def check_chat_format(gen_ids: list[int], enc: tiktoken.Encoding) -> tuple[bool, str]:
    text = render_conversation(gen_ids, enc)
    ok = (TOK_EOT in gen_ids) and TOK_USER not in gen_ids and TOK_ASSISTANT not in gen_ids
    return ok, text


def parse_tool_json(text: str) -> tuple[bool, dict | None]:
    if "<|tool_call|>" not in text:
        return False, None
    payload = text.split("<|tool_call|>", 1)[1]
    if "<|eot|>" in payload:
        payload = payload.split("<|eot|>", 1)[0]
    try:
        obj = json.loads(payload.strip())
    except json.JSONDecodeError:
        return False, None
    if not isinstance(obj, dict) or "name" not in obj:
        return False, None
    return True, obj


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc = tiktoken.get_encoding("gpt2")

    ckpt = args.ckpt or (DEFAULT_CKPT / "ckpt_step_345.pt")
    if not ckpt.exists():
        ckpt = max(DEFAULT_CKPT.glob("ckpt_step_*.pt"), key=lambda p: p.stat().st_mtime)
    ckpt = ckpt.resolve()

    model = load_model(ckpt, device)
    print(f"=== PT-D2 eval: {ckpt.name} ===\n")

    chat_pass = 0
    print("## Chat")
    for msg in CHAT_PROMPTS:
        ids = build_prompt(DEFAULT_SYSTEM, [{"role": "user", "content": msg}], enc)
        gen = generate_until_eot(
            model, ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        ok, text = check_chat_format(gen, enc)
        chat_pass += int(ok)
        print(f"{'OK' if ok else 'FAIL'} {msg!r}")
        print(text[:400])
        print()

    tool_json = 0
    tool_trigger = 0
    print("## Tools")
    for msg, expect_tool in TOOL_PROMPTS:
        ids = build_prompt(TOOL_SYSTEM, [{"role": "user", "content": msg}], enc)
        gen = generate_until_eot(
            model, ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        text = render_conversation(gen, enc)
        ok, _ = check_chat_format(gen, enc)
        has_call = "<|tool_call|>" in text
        json_ok, obj = parse_tool_json(text)
        if expect_tool and has_call:
            tool_trigger += 1
        if json_ok:
            tool_json += 1
        print(f"{'OK' if ok else 'FAIL'} {msg!r}  tool_call={has_call}  json_ok={json_ok}")
        if obj:
            print(f"  -> {obj}")
        print(text[:450])
        print()

    print("=== Summary ===")
    print(f"chat format: {chat_pass}/{len(CHAT_PROMPTS)}")
    print(f"tool trigger (math/time): {tool_trigger}/2")
    print(f"tool json valid: {tool_json}/{len(TOOL_PROMPTS)}")

    if chat_pass < len(CHAT_PROMPTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
