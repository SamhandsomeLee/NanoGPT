#!/usr/bin/env python3
"""PT-B: download SFT raw data to JSONL (no tokenization).

Datasets (all public — **no Hugging Face token required**):
  - HuggingFaceTB/smol-smoltalk              (chat)
  - HuggingFaceTB/smoltalk / smol-constraints (instruction constraints)
  - HuggingFaceTB/smoltalk / apigen-80k       (tool calling)

Optional: set HF_TOKEN or run `huggingface-cli login` if you hit rate limits.

Usage (from project root)::

    source scripts/env.sh
    pip install datasets
    python scripts/download_sft_data.py
    python scripts/download_sft_data.py --only smol-smoltalk --max-samples 1000  # smoke test

Output layout::

    data/sft/raw/
      smol_smoltalk_train.jsonl
      smol_smoltalk_val.jsonl
      smol_constraints_train.jsonl
      smol_constraints_val.jsonl
      apigen_80k_train.jsonl
      apigen_80k_val.jsonl
      manifest.json
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
import runpy
import time

runpy.run_path(str(Path(__file__).resolve().parent / "_path.py"))

from datasets import load_dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = PROJECT_ROOT / "data" / "sft" / "raw"


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    repo: str
    config: str | None
    default_max: int
    train_name: str
    val_name: str


SPECS: dict[str, DatasetSpec] = {
    "smol-smoltalk": DatasetSpec(
        key="smol-smoltalk",
        repo="HuggingFaceTB/smol-smoltalk",
        config=None,
        default_max=40_000,
        train_name="smol_smoltalk_train.jsonl",
        val_name="smol_smoltalk_val.jsonl",
    ),
    "smol-constraints": DatasetSpec(
        key="smol-constraints",
        repo="HuggingFaceTB/smoltalk",
        config="smol-constraints",
        default_max=10_000,
        train_name="smol_constraints_train.jsonl",
        val_name="smol_constraints_val.jsonl",
    ),
    "apigen-80k": DatasetSpec(
        key="apigen-80k",
        repo="HuggingFaceTB/smoltalk",
        config="apigen-80k",
        default_max=20_000,
        train_name="apigen_80k_train.jsonl",
        val_name="apigen_80k_val.jsonl",
    ),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download SFT datasets to JSONL.")
    p.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUT,
        help="directory for JSONL outputs (default: data/sft/raw)",
    )
    p.add_argument(
        "--only",
        choices=sorted(SPECS),
        default=None,
        help="download a single dataset (default: all three)",
    )
    p.add_argument("--seed", type=int, default=42, help="shuffle seed for subset sampling")
    p.add_argument(
        "--val-frac",
        type=float,
        default=0.05,
        help="fraction of --max-samples routed to val (default 0.05)",
    )
    p.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="override per-dataset sample cap (applies to each selected dataset)",
    )
    p.add_argument(
        "--shuffle-buffer",
        type=int,
        default=1_000,
        help="streaming shuffle buffer; must fill before 1st row (default 1000)",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="skip dataset if both train and val JSONL already exist",
    )
    return p.parse_args()


def normalize_row(spec: DatasetSpec, row: dict) -> dict:
    messages = row.get("messages")
    if not messages:
        raise ValueError(f"{spec.key}: missing messages field")
    out: dict = {
        "dataset": spec.key,
        "messages": messages,
    }
    if "source" in row:
        out["source"] = row["source"]
    return out


def open_stream(spec: DatasetSpec, seed: int, shuffle_buffer: int):
    kwargs: dict = {"split": "train", "streaming": True}
    if spec.config:
        ds = load_dataset(spec.repo, spec.config, **kwargs)
    else:
        ds = load_dataset(spec.repo, **kwargs)
    return ds.shuffle(seed=seed, buffer_size=shuffle_buffer)


def download_one(
    spec: DatasetSpec,
    *,
    output_dir: Path,
    max_samples: int,
    val_frac: float,
    seed: int,
    shuffle_buffer: int,
    resume: bool,
) -> dict:
    train_path = output_dir / spec.train_name
    val_path = output_dir / spec.val_name
    if resume and train_path.exists() and val_path.exists():
        train_n = sum(1 for _ in train_path.open(encoding="utf-8"))
        val_n = sum(1 for _ in val_path.open(encoding="utf-8"))
        print(f"[skip] {spec.key}: {train_path.name} ({train_n}), {val_path.name} ({val_n})")
        return {
            "dataset": spec.key,
            "skipped": True,
            "train": train_n,
            "val": val_n,
            "train_path": str(train_path),
            "val_path": str(val_path),
        }

    val_target = max(1, int(round(max_samples * val_frac)))
    train_target = max_samples - val_target
    if train_target <= 0:
        raise ValueError(f"{spec.key}: max_samples too small for val_frac={val_frac}")

    output_dir.mkdir(parents=True, exist_ok=True)
    buf = min(shuffle_buffer, max_samples)
    print(
        f"[{spec.key}] connecting to Hub + warming shuffle buffer ({buf} rows)… "
        "progress bar stays at 0% until the first row is ready; mirror can be slow."
    )
    ds = open_stream(spec, seed=seed, shuffle_buffer=buf)

    train_n = 0
    val_n = 0
    t0 = time.time()

    with train_path.open("w", encoding="utf-8") as f_train, val_path.open(
        "w", encoding="utf-8"
    ) as f_val:
        pbar = tqdm(total=max_samples, desc=spec.key, unit="row")
        for row in ds:
            if train_n + val_n >= max_samples:
                break
            record = normalize_row(spec, row)
            line = json.dumps(record, ensure_ascii=False) + "\n"
            if val_n < val_target:
                f_val.write(line)
                val_n += 1
            else:
                f_train.write(line)
                train_n += 1
            pbar.update(1)
        pbar.close()

    elapsed = time.time() - t0
    if train_n + val_n < max_samples:
        print(
            f"[warn] {spec.key}: requested {max_samples}, got {train_n + val_n} "
            "(dataset may be smaller than cap)"
        )

    print(
        f"[done] {spec.key}: train={train_n} val={val_n} "
        f"({elapsed:.1f}s) -> {train_path.name}, {val_path.name}"
    )
    return {
        "dataset": spec.key,
        "skipped": False,
        "train": train_n,
        "val": val_n,
        "train_path": str(train_path),
        "val_path": str(val_path),
        "elapsed_sec": round(elapsed, 1),
    }


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    hf_endpoint = os.environ.get("HF_ENDPOINT", "")
    if hf_endpoint:
        print(f"HF_ENDPOINT={hf_endpoint}")
    else:
        print("tip: source scripts/env.sh sets HF_ENDPOINT=https://hf-mirror.com")

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        print("HF token: detected (optional, not required for these datasets)")
    else:
        print("HF token: not set (OK — smol-smoltalk / smoltalk subsets are public)")

    keys = [args.only] if args.only else list(SPECS)
    manifest: list[dict] = []
    for key in keys:
        spec = SPECS[key]
        max_samples = args.max_samples if args.max_samples is not None else spec.default_max
        manifest.append(
            download_one(
                spec,
                output_dir=output_dir,
                max_samples=max_samples,
                val_frac=args.val_frac,
                seed=args.seed,
                shuffle_buffer=args.shuffle_buffer,
                resume=args.resume,
            )
        )

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "seed": args.seed,
                "val_frac": args.val_frac,
                "datasets": manifest,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nmanifest -> {manifest_path}")


if __name__ == "__main__":
    main()
