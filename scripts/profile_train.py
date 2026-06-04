#!/usr/bin/env python3
"""Stage 4: 150–200 steps; record tokens/sec, GPU util, MFU."""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parent / "_path.py"))

# TODO: real dataloader from DATA_DIR or data/


def main() -> None:
    raise NotImplementedError("profile_train — need data/*.bin and train_pretrain skeleton")


if __name__ == "__main__":
    main()
