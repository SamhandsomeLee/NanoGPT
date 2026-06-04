#!/usr/bin/env python3
"""Stage 2: overfit a single batch; loss should -> ~0."""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parent / "_path.py"))

# TODO: fixed batch, AdamW, 300–500 steps


def main() -> None:
    raise NotImplementedError("overfit_one_batch — pass stage 1 first")


if __name__ == "__main__":
    main()
