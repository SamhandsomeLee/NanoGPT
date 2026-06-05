"""mmap .bin dataloader (nanoGPT-style random slices)."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"


def resolve_data_dir() -> Path:
    env = os.environ.get("DATA_DIR", "").strip()
    if env:
        return Path(env).resolve()
    return DEFAULT_DATA_DIR.resolve()


def count_tokens(path: Path) -> int:
    return path.stat().st_size // 2


class BinLoader:
    """Random (B, T) slices from a uint16 token .bin via memmap."""

    def __init__(
        self,
        path: Path,
        *,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        seed: int = 0,
    ) -> None:
        if not path.exists():
            raise FileNotFoundError(path)
        self.path = path
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.device = device
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.n_tokens = int(self.data.shape[0])
        # Need seq_len+1 tokens for next-token (x, y) pair.
        if self.n_tokens <= seq_len + 1:
            raise ValueError(f"{path} too small for seq_len={seq_len}")
        self._rng = np.random.default_rng(seed)

    def get_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return inputs/targets shaped (B, seq_len) for next-token CE."""
        high = self.n_tokens - self.seq_len - 1
        starts = self._rng.integers(0, high, size=self.batch_size)
        rows = np.empty((self.batch_size, self.seq_len + 1), dtype=np.int64)
        for i, start in enumerate(starts):
            rows[i] = self.data[start : start + self.seq_len + 1]
        batch = torch.from_numpy(rows).to(device=self.device)
        return batch[:, :-1], batch[:, 1:]
