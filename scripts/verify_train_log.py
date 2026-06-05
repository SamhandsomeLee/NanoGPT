#!/usr/bin/env python3
"""Smoke test: TrainLogger writes logs/train.csv (and optional wandb offline)."""
from __future__ import annotations

import os
from pathlib import Path
import runpy
import tempfile

runpy.run_path(str(Path(__file__).resolve().parent / "_path.py"))

from src.train_log import TrainLogger, StepTimer


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "train.csv"
        os.environ.setdefault("WANDB_MODE", "disabled")

        logger = TrainLogger(csv_path=csv_path, use_wandb=False, log_tokens_every=2)
        timer = StepTimer()

        for step in range(1, 6):
            record = logger.log_step(
                step=step,
                train_loss=4.5 - step * 0.1,
                lr=6e-4 * (0.99**step),
                step_time_s=timer.lap() or 0.25,
                batch_tokens=4 * 1024,
                val_loss=3.8 if step == 4 else None,
            )
            print(
                f"step={record.step} loss={record.train_loss:.4f} lr={record.lr:.2e} "
                f"tps={record.tokens_per_sec} gpu={record.gpu_util_pct}"
            )

        logger.finish()

        text = csv_path.read_text(encoding="utf-8")
        assert "train_loss" in text.splitlines()[0]
        assert text.count("\n") >= 5
        print(f"OK: verify_train_log -> {csv_path}")
        print(csv_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
