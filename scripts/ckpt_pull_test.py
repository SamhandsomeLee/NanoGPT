#!/usr/bin/env python3
"""Stage 0.3: save fake ckpt -> push -> delete local -> pull -> load."""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parent / "_path.py"))

# TODO: integrate with your ckpt_push.sh backend (OSS / HF / scp)


def main() -> None:
    raise NotImplementedError(
        "ckpt_pull_test — configure scripts/ckpt_push.sh first"
    )


if __name__ == "__main__":
    main()
