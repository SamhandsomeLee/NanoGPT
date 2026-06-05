#!/usr/bin/env python3
"""Stage 1.7: param count, forward/backward, no NaN."""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parent / "_path.py"))

import torch

from src.config import GPTConfig
from src.model import GPT


def main() -> None:
    torch.manual_seed(0)
    cfg = GPTConfig()
    cfg.validate()
    model = GPT(cfg)

    n_params = sum(p.numel() for p in model.parameters())
    expected = cfg.estimate_params()
    print(f"params={n_params:,} expected={expected:,}")
    assert n_params == expected, "param count mismatch vs estimate_params"
    # GQA + tied emb lands ~114M; plan's 120–130M is MHA-scale — keep a loose sanity band
    assert 110_000_000 <= n_params <= 130_000_000, "param count outside sanity range"

    idx = torch.randint(0, cfg.vocab_size, (2, 128))
    targets = torch.randint(0, cfg.vocab_size, (2, 128))
    loss = model(idx, targets)
    print(f"loss={loss.item():.4f}")
    assert not torch.isnan(loss), "loss is NaN"
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"missing grad: {name}"

    model_bf16 = GPT(cfg)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        logits = model_bf16(idx)
    assert logits.shape == (2, 128, cfg.vocab_size)
    assert not torch.isnan(logits).any(), "bf16 logits contain NaN"

    logits_infer = model(idx)
    assert logits_infer.shape == (2, 128, cfg.vocab_size)

    print("OK: verify_model")


if __name__ == "__main__":
    main()
