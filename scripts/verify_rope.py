#!/usr/bin/env python3
"""Stage 1.3: RoPE relative position property."""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parent / "_path.py"))

# TODO: implement after build_rope_cache / apply_rope


def main() -> None:
    raise NotImplementedError("verify_rope — implement RoPE in src/model.py first")


if __name__ == "__main__":
    main()
