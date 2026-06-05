"""Checkpoint save/load for pretrain resume."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import re

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from src.config import GPTConfig

CKPT_GLOB = "ckpt_step_*.pt"
_CKPT_RE = re.compile(r"ckpt_step_(\d+)\.pt$")


def checkpoint_path(ckpt_dir: Path, step: int) -> Path:
    return ckpt_dir / f"ckpt_step_{step}.pt"


def find_latest_checkpoint(ckpt_dir: Path) -> Path | None:
    best_step = -1
    best_path: Path | None = None
    for path in ckpt_dir.glob(CKPT_GLOB):
        match = _CKPT_RE.search(path.name)
        if not match:
            continue
        step = int(match.group(1))
        if step > best_step:
            best_step = step
            best_path = path
    return best_path


def save_checkpoint(
    path: Path,
    *,
    step: int,
    model: nn.Module,
    optimizer: Optimizer | None = None,
    scheduler: LRScheduler | None = None,
    config: GPTConfig | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "config": asdict(config) if config is not None else None,
    }
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def normalize_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip torch.compile `_orig_mod.` prefix from saved weights."""
    if not any(k.startswith("_orig_mod.") for k in state_dict):
        return state_dict
    return {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}


def load_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: Optimizer | None = None,
    scheduler: LRScheduler | None = None,
    map_location: str | torch.device = "cpu",
) -> dict:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(normalize_state_dict(payload["model"]))
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None and payload.get("scheduler") is not None:
        scheduler.load_state_dict(payload["scheduler"])
    return payload


def max_param_diff(a: nn.Module, b: nn.Module) -> float:
    diffs: list[float] = []
    for (n1, p1), (n2, p2) in zip(a.named_parameters(), b.named_parameters()):
        if n1 != n2:
            raise ValueError(f"parameter name mismatch: {n1!r} vs {n2!r}")
        diffs.append((p1 - p2).abs().max().item())
    return max(diffs) if diffs else 0.0
