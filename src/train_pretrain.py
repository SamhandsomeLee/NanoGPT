"""Pretrain on FineWeb-Edu .bin — stage 5. Run from project root."""
from __future__ import annotations

import argparse
import math
import os
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn

from src.ckpt import (
    checkpoint_path,
    find_latest_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from src.config import GPTConfig
from src.data import BinLoader, resolve_data_dir
from src.model import GPT
from src.train_log import StepTimer, TrainLogger

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CKPT_DIR = PROJECT_ROOT / "ckpt"

# Plan defaults: 2.5B tokens / 5000 steps => 500k tokens/step
DEFAULT_TOTAL_STEPS = 5000
DEFAULT_TARGET_TOKENS = 2_500_000_000


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pretrain GPT-124M on train.bin / val.bin.")
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    p.add_argument("--micro-batch", type=int, default=32)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--total-steps", type=int, default=DEFAULT_TOTAL_STEPS)
    p.add_argument("--target-tokens", type=int, default=DEFAULT_TARGET_TOKENS)
    p.add_argument("--peak-lr", type=float, default=6e-4)
    p.add_argument("--min-lr", type=float, default=6e-5)
    p.add_argument("--warmup-steps", type=int, default=150)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--adam-eps", type=float, default=1e-8)
    p.add_argument("--clip-grad", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--val-batches", type=int, default=20)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--resume", action="store_true", help="resume from latest ckpt_step_*.pt")
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--dtype", default="bf16", choices=("auto", "bf16", "fp32"))
    p.add_argument("--use-compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--max-steps", type=int, default=0, help="debug: stop early (0=all)")
    return p.parse_args()


def pick_device(choice: str) -> torch.device:
    if choice == "cuda":
        return torch.device("cuda")
    if choice == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pick_dtype(choice: str, device: torch.device) -> torch.dtype:
    if choice == "fp32":
        return torch.float32
    if choice == "bf16":
        return torch.bfloat16
    return torch.bfloat16 if device.type == "cuda" else torch.float32


def auto_grad_accum(target_tokens: int, total_steps: int, micro_batch: int, seq_len: int) -> int:
    tokens_per_step = target_tokens / total_steps
    per_micro = micro_batch * seq_len
    accum = int(round(tokens_per_step / per_micro))
    return max(1, accum)


def build_optimizer(
    model: nn.Module,
    *,
    peak_lr: float,
    weight_decay: float,
    eps: float,
) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for param in model.parameters():
        (decay if param.ndim >= 2 else no_decay).append(param)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=peak_lr, betas=(0.9, 0.95), eps=eps)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    warmup_steps: int,
    total_steps: int,
    peak_lr: float,
    min_lr: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(step: int) -> float:
        # LambdaLR passes 0 on first step() after init; treat as step 1 for warmup.
        s = step + 1
        if s < warmup_steps:
            return s / max(1, warmup_steps)
        if s >= total_steps:
            return min_lr / peak_lr
        progress = (s - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return (min_lr + (peak_lr - min_lr) * cosine) / peak_lr

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


@torch.no_grad()
def estimate_val_loss(
    model: GPT,
    val_loader: BinLoader,
    *,
    n_batches: int,
    dtype: torch.dtype,
    device_type: str,
) -> float:
    model.eval()
    losses: list[float] = []
    for _ in range(n_batches):
        x, y = val_loader.get_batch()
        with torch.autocast(device_type=device_type, dtype=dtype, enabled=dtype == torch.bfloat16):
            losses.append(model(x, y).item())
    model.train()
    return sum(losses) / len(losses)


def maybe_resume(
    *,
    ckpt_dir: Path,
    resume: bool,
    model: GPT,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    device: torch.device,
) -> int:
    path = find_latest_checkpoint(ckpt_dir)
    if not resume:
        return 0
    if path is None:
        raise FileNotFoundError(f"--resume set but no checkpoint in {ckpt_dir}")
    payload = load_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        map_location=device,
    )
    step = int(payload["step"])
    print(f"resumed from {path} at step={step}")
    return step


def train_step(
    model: GPT,
    train_loader: BinLoader,
    optimizer: torch.optim.Optimizer,
    *,
    grad_accum: int,
    clip_grad: float,
    dtype: torch.dtype,
    device_type: str,
) -> float:
    optimizer.zero_grad(set_to_none=True)
    loss_sum = 0.0
    for _ in range(grad_accum):
        x, y = train_loader.get_batch()
        with torch.autocast(device_type=device_type, dtype=dtype, enabled=dtype == torch.bfloat16):
            loss = model(x, y) / grad_accum
        loss.backward()
        loss_sum += loss.item() * grad_accum
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
    if not torch.isfinite(grad_norm):
        raise RuntimeError(f"non-finite grad_norm={float(grad_norm)}")
    optimizer.step()
    return loss_sum / grad_accum


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = pick_device(args.device)
    dtype = pick_dtype(args.dtype, device)
    data_dir = (args.data_dir or resolve_data_dir()).resolve()
    ckpt_dir = args.ckpt_dir.resolve()
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_path = data_dir / "train.bin"
    val_path = data_dir / "val.bin"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(f"need {train_path} and {val_path}")

    cfg = GPTConfig()
    cfg.validate()
    if args.seq_len > cfg.block_size:
        raise ValueError(f"seq_len {args.seq_len} > block_size {cfg.block_size}")

    grad_accum = (
        auto_grad_accum(args.target_tokens, args.total_steps, args.micro_batch, args.seq_len)
        if args.grad_accum <= 0
        else args.grad_accum
    )
    tokens_per_step = args.micro_batch * args.seq_len * grad_accum
    total_steps = args.max_steps or args.total_steps

    model = GPT(cfg).to(device)
    optimizer = build_optimizer(
        model,
        peak_lr=args.peak_lr,
        weight_decay=args.weight_decay,
        eps=args.adam_eps,
    )
    scheduler = build_scheduler(
        optimizer,
        warmup_steps=args.warmup_steps,
        total_steps=args.total_steps,
        peak_lr=args.peak_lr,
        min_lr=args.min_lr,
    )

    start_step = maybe_resume(
        ckpt_dir=ckpt_dir,
        resume=args.resume,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
    )

    if args.use_compile and device.type == "cuda":
        print("torch.compile enabled (first steps may be slow)")
        model = torch.compile(model)

    train_loader = BinLoader(
        train_path,
        batch_size=args.micro_batch,
        seq_len=args.seq_len,
        device=device,
        seed=args.seed + start_step,
    )
    val_loader = BinLoader(
        val_path,
        batch_size=args.micro_batch,
        seq_len=args.seq_len,
        device=device,
        seed=args.seed + 10_000,
    )

    log_config = {
        **asdict(cfg),
        "micro_batch": args.micro_batch,
        "seq_len": args.seq_len,
        "grad_accum": grad_accum,
        "tokens_per_step": tokens_per_step,
        "total_steps": total_steps,
        "peak_lr": args.peak_lr,
        "min_lr": args.min_lr,
        "warmup_steps": args.warmup_steps,
        "use_compile": args.use_compile and device.type == "cuda",
        "adam_eps": args.adam_eps,
    }
    logger = TrainLogger(wandb_config=log_config, gpu_device_index=device.index or 0)
    timer = StepTimer()

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"device={device} dtype={dtype} params={n_params:,} "
        f"micro_batch={args.micro_batch} seq_len={args.seq_len} grad_accum={grad_accum} "
        f"tokens/step={tokens_per_step:,} steps={total_steps} data={data_dir}"
    )

    model.train()
    for step in range(start_step + 1, total_steps + 1):
        train_loss = train_step(
            model,
            train_loader,
            optimizer,
            grad_accum=grad_accum,
            clip_grad=args.clip_grad,
            dtype=dtype,
            device_type=device.type,
        )
        scheduler.step()
        lr = scheduler.get_last_lr()[0]

        val_loss = None
        if step % args.eval_every == 0:
            val_loss = estimate_val_loss(
                model,
                val_loader,
                n_batches=args.val_batches,
                dtype=dtype,
                device_type=device.type,
            )
            save_checkpoint(
                checkpoint_path(ckpt_dir, step),
                step=step,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                config=cfg,
            )
            print(f"step {step:5d}  ckpt+val  val_loss={val_loss:.4f}")

        logger.log_step(
            step=step,
            train_loss=train_loss,
            lr=lr,
            step_time_s=timer.lap(),
            batch_tokens=tokens_per_step,
            val_loss=val_loss,
        )

        if step == 1 or step % 50 == 0 or step == total_steps:
            msg = f"step {step:5d}  train_loss={train_loss:.4f}  lr={lr:.2e}"
            if val_loss is not None:
                msg += f"  val_loss={val_loss:.4f}"
            print(msg)

    if total_steps % args.eval_every != 0:
        val_loss = estimate_val_loss(
            model,
            val_loader,
            n_batches=args.val_batches,
            dtype=dtype,
            device_type=device.type,
        )
        save_checkpoint(
            checkpoint_path(ckpt_dir, total_steps),
            step=total_steps,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            config=cfg,
        )
        logger.log_step(
            step=total_steps,
            train_loss=train_loss,
            lr=scheduler.get_last_lr()[0],
            step_time_s=0.0,
            batch_tokens=tokens_per_step,
            val_loss=val_loss,
        )
        print(f"final ckpt step={total_steps} val_loss={val_loss:.4f}")

    logger.finish()
    print("OK: train_pretrain finished")


if __name__ == "__main__":
    main()
