"""Train/val metrics: local CSV and optional wandb."""
from __future__ import annotations

import csv
import os
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = PROJECT_ROOT / "logs" / "train.csv"

CSV_FIELDS = (
    "timestamp",
    "step",
    "train_loss",
    "val_loss",
    "lr",
    "tokens_per_sec",
    "gpu_util_pct",
    "elapsed_s",
)


@dataclass
class StepRecord:
    step: int
    train_loss: float
    lr: float
    elapsed_s: float
    tokens_per_sec: float | None = None
    gpu_util_pct: float | None = None
    val_loss: float | None = None


def query_gpu_util_pct(device_index: int = 0) -> float | None:
    """Best-effort GPU utilization via nvidia-smi (percent)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={device_index}",
                "--query-gpu=utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
        return float(out.strip().splitlines()[0])
    except (FileNotFoundError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def tokens_per_sec(batch_tokens: int, step_time_s: float) -> float | None:
    if step_time_s < 1e-3:
        return None
    return batch_tokens / step_time_s


class TrainLogger:
    """Write train metrics to CSV and optionally wandb."""

    def __init__(
        self,
        *,
        csv_path: Path | None = None,
        use_wandb: bool | None = None,
        wandb_project: str | None = None,
        wandb_run_name: str | None = None,
        wandb_config: dict[str, Any] | None = None,
        gpu_device_index: int = 0,
        log_gpu_every: int = 1,
        log_tokens_every: int = 50,
    ) -> None:
        self.csv_path = (csv_path or Path(os.environ.get("TRAIN_LOG_CSV", DEFAULT_CSV))).resolve()
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.gpu_device_index = gpu_device_index
        self.log_gpu_every = max(1, log_gpu_every)
        self.log_tokens_every = max(1, log_tokens_every)
        self._wandb = None
        self._run = None

        if use_wandb is None:
            mode = os.environ.get("WANDB_MODE", "offline").lower()
            use_wandb = mode not in ("disabled", "off", "false", "0")

        if use_wandb:
            try:
                import wandb
            except ImportError:
                print("WARN: wandb not installed; logging to CSV only")
                use_wandb = False
            else:
                self._wandb = wandb

        if use_wandb:
            self._run = wandb.init(
                project=wandb_project or os.environ.get("WANDB_PROJECT", "nanogpt-124m"),
                name=wandb_run_name or os.environ.get("WANDB_RUN_NAME"),
                mode=os.environ.get("WANDB_MODE", "offline"),
                config=wandb_config or {},
                reinit=True,
            )

        self._write_csv_header_if_needed()

    def _write_csv_header_if_needed(self) -> None:
        if self.csv_path.exists() and self.csv_path.stat().st_size > 0:
            return
        with self.csv_path.open("w", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=CSV_FIELDS).writeheader()

    def _row(self, record: StepRecord) -> dict[str, Any]:
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "step": record.step,
            "train_loss": f"{record.train_loss:.6f}",
            "val_loss": "" if record.val_loss is None else f"{record.val_loss:.6f}",
            "lr": f"{record.lr:.6e}",
            "tokens_per_sec": ""
            if record.tokens_per_sec is None
            else f"{record.tokens_per_sec:.2f}",
            "gpu_util_pct": ""
            if record.gpu_util_pct is None
            else f"{record.gpu_util_pct:.1f}",
            "elapsed_s": f"{record.elapsed_s:.3f}",
        }

    def log_step(
        self,
        *,
        step: int,
        train_loss: float,
        lr: float,
        step_time_s: float,
        batch_tokens: int | None = None,
        val_loss: float | None = None,
        include_gpu: bool | None = None,
        include_tokens: bool | None = None,
    ) -> StepRecord:
        tps = None
        if include_tokens is None:
            include_tokens = step % self.log_tokens_every == 0 or step == 1
        if include_tokens and batch_tokens is not None:
            tps = tokens_per_sec(batch_tokens, step_time_s)

        gpu = None
        if include_gpu is None:
            include_gpu = step % self.log_gpu_every == 0
        if include_gpu:
            gpu = query_gpu_util_pct(self.gpu_device_index)

        record = StepRecord(
            step=step,
            train_loss=train_loss,
            lr=lr,
            elapsed_s=step_time_s,
            tokens_per_sec=tps,
            gpu_util_pct=gpu,
            val_loss=val_loss,
        )

        with self.csv_path.open("a", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=CSV_FIELDS).writerow(self._row(record))

        if self._wandb is not None:
            payload: dict[str, float] = {
                "train/loss": train_loss,
                "train/lr": lr,
                "time/step_s": step_time_s,
            }
            if val_loss is not None:
                payload["val/loss"] = val_loss
            if tps is not None:
                payload["train/tokens_per_sec"] = tps
            if gpu is not None:
                payload["train/gpu_util_pct"] = gpu
            self._wandb.log(payload, step=step)

        return record

    def finish(self) -> None:
        if self._run is not None:
            self._run.finish()


class StepTimer:
    """Measure wall time between train steps."""

    def __init__(self) -> None:
        self._t0 = time.perf_counter()

    def lap(self) -> float:
        now = time.perf_counter()
        dt = now - self._t0
        self._t0 = now
        return dt
