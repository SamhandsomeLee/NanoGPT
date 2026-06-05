#!/usr/bin/env python3
"""Stage 0.3: fake ckpt -> push -> delete local -> pull -> load (max diff < 1e-6)."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parent / "_path.py"))

import torch

from src.ckpt import checkpoint_path, load_checkpoint, max_param_diff, save_checkpoint
from src.config import GPTConfig
from src.model import GPT

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CKPT_DIR = PROJECT_ROOT / "ckpt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Round-trip checkpoint push/pull smoke test.")
    p.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    p.add_argument(
        "--backend",
        default=os.environ.get("CKPT_BACKEND", "local"),
        choices=("local", "oss", "hf", "scp"),
        help="must match scripts/ckpt_push.sh / ckpt_pull.sh",
    )
    p.add_argument(
        "--remote",
        default=os.environ.get("CKPT_REMOTE", ""),
        help="remote target (oss://..., HF repo id, scp user@host:path, or local dir)",
    )
    p.add_argument("--n-layer", type=int, default=2, help="small model for fast test (default 2)")
    p.add_argument("--keep-local", action="store_true", help="do not delete local ckpt after push")
    return p.parse_args()


def run_script(name: str, env: dict[str, str]) -> None:
    script = PROJECT_ROOT / "scripts" / name
    print(f"\n>> bash {script.name}  (CKPT_BACKEND={env['CKPT_BACKEND']})")
    subprocess.run(["bash", str(script)], check=True, env=env, cwd=PROJECT_ROOT)


def main() -> None:
    args = parse_args()
    ckpt_dir = args.ckpt_dir.resolve()
    remote = args.remote or ("/tmp/nanogpt-ckpt-remote" if args.backend == "local" else "")
    if not remote:
        raise SystemExit(
            f"--remote or CKPT_REMOTE is required for backend={args.backend!r}"
        )

    env = os.environ.copy()
    env["CKPT_DIR"] = str(ckpt_dir)
    env["CKPT_BACKEND"] = args.backend
    env["CKPT_REMOTE"] = remote

    cfg = GPTConfig(n_layer=args.n_layer)
    cfg.validate()
    torch.manual_seed(0)

    model = GPT(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    ref_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    ckpt_file = checkpoint_path(ckpt_dir, step=0)
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    save_checkpoint(
        ckpt_file,
        step=0,
        model=model,
        optimizer=optimizer,
        config=cfg,
    )
    size_mb = ckpt_file.stat().st_size / (1024 * 1024)
    print(f"saved fake ckpt: {ckpt_file} ({size_mb:.2f} MB, n_layer={args.n_layer})")

    run_script("ckpt_push.sh", env)

    if not args.keep_local:
        shutil.rmtree(ckpt_dir)
        print(f"deleted local {ckpt_dir}")

    run_script("ckpt_pull.sh", env)

    if not ckpt_file.exists():
        raise FileNotFoundError(f"pulled checkpoint missing: {ckpt_file}")

    model2 = GPT(cfg)
    payload = load_checkpoint(ckpt_file, model=model2, map_location="cpu")
    assert payload["step"] == 0
    assert payload["config"]["n_layer"] == args.n_layer

    model.load_state_dict(ref_state)
    diff = max_param_diff(model, model2)
    print(f"max_param_diff={diff:.6e}")
    if diff >= 1e-6:
        raise AssertionError(f"round-trip weight mismatch: max_param_diff={diff}")

    print("OK: ckpt_pull_test")


if __name__ == "__main__":
    main()
