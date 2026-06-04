#!/usr/bin/env python3
"""Stage 6: HellaSwag 4-way likelihood; target acc 29–31%."""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parent / "_path.py"))

# TODO: load base ckpt, score endings


def main() -> None:
    raise NotImplementedError("eval_hellaswag — need stage 5 checkpoint")


if __name__ == "__main__":
    main()
