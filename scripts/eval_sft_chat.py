#!/usr/bin/env python3
"""PT-D1 spot-check: chat-format generation from SFT checkpoint."""
from __future__ import annotations

import argparse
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
from src.sft_convert import DEFAULT_SYSTEM
from src.ckpt import load_checkpoint
from src.config import GPTConfig
from src.model import GPT

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CKPT = PROJECT_ROOT / "ckpt" / "sft_chat"

SPOT_PROMPTS = [
    "What is 2+2?",
    "Say hello in one sentence.",
    "List three colors.",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PT-D1 chat spot-check generation.")
    p.add_argument("--ckpt", type=Path, default=None)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--max-new-tokens", type=int, default=150)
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
    stop_ids: set[int],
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
        if next_id in stop_ids:
            break
    return generated


def check_format(gen_ids: list[int], enc: tiktoken.Encoding) -> dict:
    has_eot = TOK_EOT in gen_ids
    has_user = TOK_USER in gen_ids
    has_asst_role = TOK_ASSISTANT in gen_ids
    text = render_conversation(gen_ids, enc)
    return {
        "has_eot": has_eot,
        "role_leak": has_user or has_asst_role,
        "text": text,
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc = tiktoken.get_encoding("gpt2")

    ckpt = args.ckpt
    if ckpt is None:
        ckpt = DEFAULT_CKPT / "ckpt_step_381.pt"
        if not ckpt.exists():
            ckpt = max(DEFAULT_CKPT.glob("ckpt_step_*.pt"), key=lambda p: p.stat().st_mtime)
    ckpt = ckpt.resolve()
    if not ckpt.exists():
        raise FileNotFoundError(ckpt)

    model = load_model(ckpt, device)
    print(f"ckpt: {ckpt}")
    print(f"device: {device}\n")

    failures = 0
    for i, user_msg in enumerate(SPOT_PROMPTS):
        prompt_ids = build_prompt(DEFAULT_SYSTEM, [{"role": "user", "content": user_msg}], enc)
        gen_ids = generate_until_eot(
            model,
            prompt_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            stop_ids={TOK_EOT},
        )
        info = check_format(gen_ids, enc)
        ok = info["has_eot"] and not info["role_leak"]
        failures += 0 if ok else 1
        print(f"--- spot {i+1}: {user_msg!r} ---")
        print(f"format_ok={ok}  has_eot={info['has_eot']}  role_leak={info['role_leak']}")
        print(info["text"][:500])
        print()

    print(f"spot-check: {len(SPOT_PROMPTS)-failures}/{len(SPOT_PROMPTS)} passed format gates")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
