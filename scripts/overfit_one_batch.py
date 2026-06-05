#!/usr/bin/env python3
"""Stage 2: overfit a single batch; loss should -> ~0."""
from __future__ import annotations

import argparse
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parent / "_path.py"))

import torch
import torch.nn.functional as F

from src.config import GPTConfig
from src.model import GPT


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Overfit one fixed batch (stage 2 smoke test).")
    p.add_argument("--steps", type=int, default=400, help="optimizer steps (plan: 300–500)")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--print-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="auto: cuda if available",
    )
    return p.parse_args()


def pick_device(choice: str) -> torch.device:
    if choice == "cuda":
        return torch.device("cuda")
    if choice == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    autocast_device = device.type

    cfg = GPTConfig()
    cfg.validate()
    if args.seq_len > cfg.block_size:
        raise ValueError(f"seq_len {args.seq_len} > block_size {cfg.block_size}")

    model = GPT(cfg).to(device)
    model.train()

    # Fixed batch for the whole run (next-token: inputs[:, :-1] -> targets[:, 1:])
    idx = torch.randint(
        0,
        cfg.vocab_size,
        (args.batch_size, args.seq_len),
        device=device,
        generator=torch.Generator(device=device).manual_seed(args.seed),
    )
    inputs = idx[:, :-1]
    targets = idx[:, 1:]

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95))

    print(
        f"device={device} dtype={dtype} batch={args.batch_size} seq={args.seq_len} "
        f"steps={args.steps} lr={args.lr}"
    )
    print(f"initial CE upper bound ~ log(vocab) = {torch.log(torch.tensor(cfg.vocab_size)).item():.4f}")

    final_loss = float("nan")
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=autocast_device, dtype=dtype, enabled=dtype == torch.bfloat16):
            loss = model(inputs, targets)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}: {loss.item()}")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        final_loss = loss.item()

        if step == 1 or step % args.print_every == 0 or step == args.steps:
            print(f"step {step:4d}  loss={final_loss:.6f}  grad_norm={float(grad_norm):.4f}")

    print(f"final loss={final_loss:.6f}")
    if final_loss >= 0.1:
        print("WARN: loss did not reach <0.1 — try more steps, lower lr, or run on GPU")
    else:
        print("OK: overfit_one_batch (loss < 0.1)")


if __name__ == "__main__":
    main()
