#!/usr/bin/env python3
"""Stage 1.7: param count 120–130M, forward/backward, no NaN."""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parent / "_path.py"))

# TODO: implement after GPT class


def main() -> None:
    raise NotImplementedError("verify_model — implement GPT in src/model.py first")


if __name__ == "__main__":
    main()
