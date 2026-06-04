#!/usr/bin/env python3
"""Stage 1.5: GQA with n_kv_head==n_head degrades to MHA."""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parent / "_path.py"))

# TODO: implement after CausalSelfAttention


def main() -> None:
    raise NotImplementedError("verify_gqa — implement attention in src/model.py first")


if __name__ == "__main__":
    main()
