#!/usr/bin/env python3
"""Stage 3: FineWeb-Edu -> data/train.bin, data/val.bin (uint16)."""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parent / "_path.py"))

# TODO: stream HF dataset, tiktoken gpt2, eot between docs


def main() -> None:
    raise NotImplementedError("prepare_data — see doc/nanoGPT-124M-详细实现计划.md §阶段 3")


if __name__ == "__main__":
    main()
