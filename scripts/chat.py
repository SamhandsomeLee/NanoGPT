#!/usr/bin/env python3
"""Multi-turn chat REPL for SFT models (PT-A template).

Usage::

    # interactive (default ckpt: ckpt/sft_full latest)
    python scripts/chat.py

    # specify checkpoint
    python scripts/chat.py --ckpt ckpt/sft_chat/ckpt_step_381.pt

    # single turn
    python scripts/chat.py --once "What is 2+2?"

    # tool harness (latest sft_full + tool loop)
    python scripts/chat.py --allow-tool-call --ckpt ckpt/sft_full/ckpt_step_345.pt
    python scripts/chat.py --allow-tool-call --once "What is 23 * 47?"
    python scripts/chat.py --allow-tool-call --verify

Commands in REPL: ``/reset``, ``/quit`` (or ``quit``)
"""
from __future__ import annotations

import argparse
from pathlib import Path
import runpy
import sys

runpy.run_path(str(Path(__file__).resolve().parent / "_path.py"))

import torch
import tiktoken

from src.chat_generate import reply_assistant, trim_history_for_context
from src.ckpt import load_checkpoint
from src.config import GPTConfig
from src.harness import (
    DEFAULT_TOOL_SYSTEM,
    chat_with_tools,
    format_tool_trace,
    parse_tool_call,
)
from src.model import GPT
from src.sft_convert import DEFAULT_SYSTEM

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CKPT_DIRS = (
    PROJECT_ROOT / "ckpt" / "sft_chat",
    PROJECT_ROOT / "ckpt" / "sft_full",
)
TOOL_CKPT_DIRS = (
    PROJECT_ROOT / "ckpt" / "sft_full",
    PROJECT_ROOT / "ckpt" / "sft_chat",
)

DEMO_TURNS = (
    "My name is Alice.",
    "What is my name?",
    "Say hello in one short sentence.",
)
TOOL_DEMO_TURNS = (
    "What is 23 * 47?",
    "What time is it now?",
    "Say hi without using any tools.",
)
VERIFY_CHAT = (
    "What is 2+2?",
    "Say hello in one sentence.",
)
VERIFY_TOOLS = (
    ("What is 23 * 47?", True),
    ("What time is it now?", True),
    ("Say hi without using any tools.", False),
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-turn chat with SFT checkpoint.")
    p.add_argument("--ckpt", type=Path, default=None, help="checkpoint .pt path")
    p.add_argument("--system", type=str, default=DEFAULT_SYSTEM, help="system prompt")
    p.add_argument("--temperature", type=float, default=0.3)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--repetition-penalty", type=float, default=1.15)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--once", type=str, default="", help="single user message then exit")
    p.add_argument(
        "--demo",
        action="store_true",
        help="run built-in multi-turn demo and exit (smoke test)",
    )
    p.add_argument(
        "--allow-tool-call",
        action="store_true",
        help="enable tool harness loop (prefers ckpt/sft_full, tool system prompt)",
    )
    p.add_argument(
        "--verify",
        action="store_true",
        help="run chat + tool format checks and exit (implies --allow-tool-call)",
    )
    return p.parse_args()


def pick_device(choice: str) -> torch.device:
    if choice == "cuda":
        return torch.device("cuda")
    if choice == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_ckpt(path: Path | None, *, prefer_full: bool = False) -> Path:
    if path is not None:
        path = path.resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        return path
    dirs = TOOL_CKPT_DIRS if prefer_full else DEFAULT_CKPT_DIRS
    for d in dirs:
        steps = sorted(d.glob("ckpt_step_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
        if steps:
            return steps[-1].resolve()
    raise FileNotFoundError(
        "no SFT checkpoint found; pass --ckpt or train sft_chat/sft_full first"
    )


def load_model(ckpt: Path, device: torch.device) -> GPT:
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**(payload.get("config") or {}))
    model = GPT(cfg).to(device)
    load_checkpoint(ckpt, model=model, map_location=device)
    model.eval()
    return model


def effective_system(args: argparse.Namespace) -> str:
    if args.allow_tool_call and args.system == DEFAULT_SYSTEM:
        return DEFAULT_TOOL_SYSTEM
    return args.system


def respond(
    model: GPT,
    enc: tiktoken.Encoding,
    *,
    system: str,
    history: list[dict[str, str]],
    args: argparse.Namespace,
) -> tuple[str, list[dict[str, str]]]:
    if args.allow_tool_call:
        return chat_with_tools(
            model,
            enc,
            system=system,
            history=history,
            failure_log=PROJECT_ROOT / "logs" / "tool_failures.txt",
            **gen_kwargs(args),
        )
    return reply_assistant(
        model,
        enc,
        system=system,
        history=history,
        **gen_kwargs(args),
    )


def print_reply(reply: str, history: list[dict[str, str]], *, show_tools: bool) -> None:
    if show_tools:
        trace = format_tool_trace(history)
        if trace:
            print(trace)
    print(f"Assistant: {reply}")


def print_banner(ckpt: Path, device: torch.device, block_size: int, *, tools: bool) -> None:
    print(f"checkpoint: {ckpt}")
    print(f"device: {device}  block_size: {block_size}")
    print(f"mode: {'tools+harness' if tools else 'chat'}")
    print("commands: /reset  /quit  (or quit)")
    print("-" * 40)


def gen_kwargs(args: argparse.Namespace) -> dict:
    return {
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "repetition_penalty": args.repetition_penalty,
        "allow_tool_call": args.allow_tool_call,
    }


def one_turn(
    model: GPT,
    enc: tiktoken.Encoding,
    *,
    system: str,
    user_msg: str,
    args: argparse.Namespace,
) -> None:
    history = [{"role": "user", "content": user_msg}]
    reply, history = respond(model, enc, system=system, history=history, args=args)
    print(f"User: {user_msg}")
    print_reply(reply, history, show_tools=args.allow_tool_call)


def demo_turns(
    model: GPT,
    enc: tiktoken.Encoding,
    *,
    system: str,
    args: argparse.Namespace,
) -> None:
    """Non-interactive multi-turn smoke test."""
    history: list[dict[str, str]] = []
    block = model.cfg.block_size
    turns = TOOL_DEMO_TURNS if args.allow_tool_call else DEMO_TURNS
    print(f"--- multi-turn demo ({'tools' if args.allow_tool_call else 'chat'}) ---")
    for user_msg in turns:
        history.append({"role": "user", "content": user_msg})
        history = trim_history_for_context(system, history, enc, max_tokens=block)
        reply, history = respond(model, enc, system=system, history=history, args=args)
        print(f"User: {user_msg}")
        print_reply(reply, history, show_tools=args.allow_tool_call)
        print()
    print(f"history turns: {len(history)}")


def repl(model: GPT, enc: tiktoken.Encoding, *, system: str, args: argparse.Namespace) -> None:
    history: list[dict[str, str]] = []
    block = model.cfg.block_size

    while True:
        try:
            user = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user:
            continue
        low = user.lower()
        if low in {"quit", "exit", "/quit", "q"}:
            break
        if low == "/reset":
            history = []
            print("(conversation reset)\n")
            continue

        history.append({"role": "user", "content": user})
        history = trim_history_for_context(system, history, enc, max_tokens=block)

        reply, history = respond(model, enc, system=system, history=history, args=args)
        print_reply(reply, history, show_tools=args.allow_tool_call)
        print()


def run_verify(
    model: GPT,
    enc: tiktoken.Encoding,
    *,
    system: str,
    args: argparse.Namespace,
) -> int:
    """Chat + tool harness smoke checks for latest sft_full."""
    print("=== verify: chat ===")
    chat_ok = 0
    for msg in VERIFY_CHAT:
        history = [{"role": "user", "content": msg}]
        reply, _ = reply_assistant(
            model, enc, system=DEFAULT_SYSTEM, history=history, **gen_kwargs(args)
        )
        ok = bool(reply.strip())
        chat_ok += int(ok)
        print(f"{'OK' if ok else 'FAIL'} {msg!r} -> {reply[:120]!r}")

    print("\n=== verify: tools (harness loop) ===")
    tool_trigger = 0
    tool_json = 0
    for msg, expect_tool in VERIFY_TOOLS:
        history = [{"role": "user", "content": msg}]
        reply, full_history = chat_with_tools(
            model,
            enc,
            system=system,
            history=history,
            failure_log=PROJECT_ROOT / "logs" / "tool_failures.txt",
            **gen_kwargs(args),
        )
        trace = format_tool_trace(full_history)
        has_call = "[tool_call]" in trace
        json_ok = False
        for line in trace.splitlines():
            if line.startswith("[tool_call]"):
                _, payload = line.split("]", 1)
                json_ok = parse_tool_call(f"<|tool_call|>{payload.strip()}") is not None
                break
        if expect_tool and has_call:
            tool_trigger += 1
        if json_ok:
            tool_json += 1
        print(f"{'OK' if reply.strip() else 'FAIL'} {msg!r}")
        if trace:
            print(trace)
        print(f"  final: {reply[:200]!r}")
        print()

    print("=== summary ===")
    print(f"chat replies: {chat_ok}/{len(VERIFY_CHAT)}")
    print(f"tool trigger (math/time): {tool_trigger}/2")
    print(f"tool json valid: {tool_json}/{len(VERIFY_TOOLS)}")
    return 0 if chat_ok == len(VERIFY_CHAT) else 1


def main() -> None:
    args = parse_args()
    if args.verify:
        args.allow_tool_call = True
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    ckpt = resolve_ckpt(args.ckpt, prefer_full=args.allow_tool_call)
    model = load_model(ckpt, device)
    enc = tiktoken.get_encoding("gpt2")
    system = effective_system(args)

    if args.verify:
        print_banner(ckpt, device, model.cfg.block_size, tools=True)
        raise SystemExit(run_verify(model, enc, system=system, args=args))
    if args.once:
        one_turn(model, enc, system=system, user_msg=args.once, args=args)
        return
    if args.demo:
        print_banner(ckpt, device, model.cfg.block_size, tools=args.allow_tool_call)
        demo_turns(model, enc, system=system, args=args)
        return

    print_banner(ckpt, device, model.cfg.block_size, tools=args.allow_tool_call)
    repl(model, enc, system=system, args=args)


if __name__ == "__main__":
    main()
