#!/usr/bin/env python3
"""Stage 1.3: RoPE relative position property."""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parent / "_path.py"))

import torch

from src.model import apply_rope, build_rope_cache


def main() -> None:
    torch.manual_seed(0)
    head_dim = 64
    seq_len = 128
    cos, sin = build_rope_cache(seq_len, head_dim)

    # One fixed q,k vector; RoPE only changes with position index m, n (not different tokens).
    q = torch.randn(1, 1, 1, head_dim)
    k = torch.randn(1, 1, 1, head_dim)

    def dot_at(m: int, n: int) -> float:
        qm = apply_rope(q, cos[:, :, m : m + 1, :], sin[:, :, m : m + 1, :])
        kn = apply_rope(k, cos[:, :, n : n + 1, :], sin[:, :, n : n + 1, :])
        return (qm * kn).sum().item()

    # same relative distance: (10,20) and (30,40) both delta=10
    d1 = dot_at(10, 20)
    d2 = dot_at(30, 40)
    print(f"same distance delta=10: dot1={d1:.6f} dot2={d2:.6f} diff={abs(d1 - d2):.6e}")
    assert abs(d1 - d2) < 1e-4, "RoPE: dot product should depend only on relative position"

    # different relative distance
    d3 = dot_at(10, 15)  # delta=5
    d4 = dot_at(10, 25)  # delta=15
    print(f"different distance: dot_delta5={d3:.6f} dot_delta15={d4:.6f}")
    assert abs(d3 - d4) > 1e-3, "RoPE: different distances should differ"

    print("OK: verify_rope")


if __name__ == "__main__":
    main()
