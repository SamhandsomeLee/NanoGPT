#!/usr/bin/env python3
"""Stage 1.2: rms_norm vs F.rms_norm."""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parent / "_path.py"))

import torch
import torch.nn.functional as F

from src.model import rms_norm


def main() -> None:
    torch.manual_seed(0)
    x = torch.randn(4, 16, 64)
    y = rms_norm(x)
    ref = F.rms_norm(x, (x.size(-1),), eps=1e-6)
    diff = (y - ref).abs().max().item()
    print(f"max_abs_diff={diff:.6e}")
    assert diff < 1e-5, "rms_norm mismatch"
    print("OK: verify_rms_norm")


if __name__ == "__main__":
    main()
