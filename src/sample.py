"""Text generation: load ckpt, sample with temperature / top-k / top-p.

Run from project root:  python -m src.sample
Or from src/:          python sample.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F
import tiktoken

from src.ckpt import find_latest_checkpoint, load_checkpoint
from src.config import GPTConfig
from src.model import GPT

DEFAULT_CKPT_DIR = PROJECT_ROOT / "ckpt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate text from a pretrained checkpoint.")
    p.add_argument("--ckpt", type=Path, default=None, help="ckpt path (default: latest in ckpt/)")
    p.add_argument("--prompt", type=str, default="", help="input prompt")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--interactive", action="store_true", help="multi-turn REPL (base model: continuation)")
    return p.parse_args()


def pick_device(choice: str) -> torch.device:
    if choice == "cuda":
        return torch.device("cuda")
    if choice == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model_from_ckpt(ckpt_path: Path, device: torch.device) -> tuple[GPT, GPTConfig]:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = payload.get("config") or {}
    cfg = GPTConfig(**cfg_dict)
    cfg.validate()
    model = GPT(cfg).to(device)
    load_checkpoint(ckpt_path, model=model, map_location=device)
    model.eval()
    return model, cfg


def apply_top_k_top_p(
    logits: torch.Tensor,
    *,
    top_k: int,
    top_p: float,
) -> torch.Tensor:
    logits = logits.clone()
    if top_k > 0:
        k = min(top_k, logits.size(-1))
        thresh = torch.topk(logits, k).values[..., -1, None]
        logits = logits.masked_fill(logits < thresh, float("-inf"))
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cumprobs = probs.cumsum(dim=-1)
        remove = cumprobs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.zeros_like(logits).scatter(-1, sorted_idx, sorted_logits)
    return logits


@torch.no_grad()
def generate(
    model: GPT,
    idx: torch.Tensor,
    *,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
) -> torch.Tensor:
    block = model.cfg.block_size
    for _ in range(max_new_tokens):
        idx_cond = idx if idx.size(1) <= block else idx[:, -block:]
        logits = model(idx_cond)
        logits = logits[:, -1, :] / max(temperature, 1e-6)
        logits = apply_top_k_top_p(logits, top_k=top_k, top_p=top_p)
        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, next_id), dim=1)
    return idx


def format_chat_prompt(user_text: str) -> str:
    return f"User: {user_text}\nAssistant:"


def run_once(
    model: GPT,
    enc: tiktoken.Encoding,
    *,
    prompt: str,
    device: torch.device,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
) -> str:
    ids = enc.encode(prompt)
    if not ids:
        raise ValueError("empty prompt after tokenization")
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = generate(
        model,
        idx,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
    )
    new_ids = out[0, len(ids) :].tolist()
    return enc.decode(new_ids)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = pick_device(args.device)

    ckpt_path = args.ckpt
    if ckpt_path is None:
        ckpt_path = find_latest_checkpoint(DEFAULT_CKPT_DIR)
    if ckpt_path is None or not ckpt_path.exists():
        raise FileNotFoundError("no checkpoint found; pass --ckpt or train first")

    model, cfg = load_model_from_ckpt(ckpt_path.resolve(), device)
    enc = tiktoken.get_encoding("gpt2")
    print(f"loaded {ckpt_path}  device={device}  block_size={cfg.block_size}")

    if args.interactive:
        print("Interactive mode (base model — continuation, not true chat).")
        print("Type 'quit' to exit.\n")
        while True:
            try:
                user = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user or user.lower() in {"quit", "exit", "q"}:
                break
            prompt = format_chat_prompt(user)
            reply = run_once(
                model,
                enc,
                prompt=prompt,
                device=device,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
            )
            print(f"Assistant: {reply.strip()}\n")
        return

    prompt = args.prompt or "The capital of France is"
    text = run_once(
        model,
        enc,
        prompt=prompt,
        device=device,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )
    print(f"=== prompt ===\n{prompt}\n=== completion ===\n{text}")


if __name__ == "__main__":
    main()
