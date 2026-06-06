"""SFT dataloader for packed tokens.bin + labels.bin."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from src.chat_template import IGNORE_LABEL

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SFT_DIR = PROJECT_ROOT / "data" / "sft" / "chat_only"


def resolve_sft_dir() -> Path:
    env = os.environ.get("SFT_DATA_DIR", "").strip()
    if env:
        return Path(env).resolve()
    return DEFAULT_SFT_DIR.resolve()


class SFTBinLoader:
    """Random (B, T) slices from packed SFT bins; y uses IGNORE_LABEL (-100)."""

    def __init__(
        self,
        data_dir: Path,
        *,
        split: str = "train",
        batch_size: int,
        seq_len: int,
        device: torch.device,
        seed: int = 0,
    ) -> None:
        tok_path = data_dir / f"{split}.tokens.bin"
        lab_path = data_dir / f"{split}.labels.bin"
        if not tok_path.exists() or not lab_path.exists():
            raise FileNotFoundError(f"need {tok_path} and {lab_path}")

        self.tokens = np.memmap(tok_path, dtype=np.uint16, mode="r")
        self.labels = np.memmap(lab_path, dtype=np.int32, mode="r")
        if self.tokens.shape != self.labels.shape:
            raise ValueError("tokens/labels length mismatch")
        if self.tokens.size <= seq_len + 1:
            raise ValueError(f"{split} too small for seq_len={seq_len}")

        self.batch_size = batch_size
        self.seq_len = seq_len
        self.device = device
        self.n_tokens = int(self.tokens.shape[0])
        self._rng = np.random.default_rng(seed)

    def get_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        high = self.n_tokens - self.seq_len - 1
        starts = self._rng.integers(0, high, size=self.batch_size)
        x = np.empty((self.batch_size, self.seq_len), dtype=np.int64)
        y = np.empty((self.batch_size, self.seq_len), dtype=np.int64)
        for i, start in enumerate(starts):
            sl = slice(start, start + self.seq_len + 1)
            toks = self.tokens[sl].astype(np.int64)
            labs = self.labels[sl].astype(np.int64)
            x[i] = toks[:-1]
            y[i] = labs[1:]
        x_t = torch.from_numpy(x).to(device=self.device)
        y_t = torch.from_numpy(y).to(device=self.device)
        return x_t, y_t
