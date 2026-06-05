#!/usr/bin/env python3
"""Stage 3: FineWeb-Edu -> data/train.bin, data/val.bin (uint16).

修改记录（相对原版）:
- TokenWriter.write 向量化: 消除 2.5B 次 Python 逐 token 循环（原主瓶颈）。
  改为按文档批量处理: 先用 int64 接住 token（避免静默回绕），向量化做
  uint16 范围检查，通过后再 astype(uint16)。buffer 改存 ndarray 列表。
- route_to_val 改用 hash: 避免 seed ^ doc_idx 在连续 doc 上产生近邻种子
  导致的弱相关。
- 删除死代码: 原 `tokens.append(eot)` 之后的 `if not tokens` 永远为假；
  改为在 append 之前检查编码结果是否为空。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import time

runpy.run_path(str(Path(__file__).resolve().parent / "_path.py"))

import numpy as np
import tiktoken
from datasets import load_dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = PROJECT_ROOT / "data"

UINT16_MAX = 65535


def subset_to_data_glob(subset: str) -> str:
    """Map FineWeb-Edu config name to a tight parquet glob.

    Using ``name=subset`` in load_dataset makes datasets recursively list the
    entire ``data/`` tree (100+ dumps) before streaming — slow and flaky on
    mirror networks. Explicit globs hit only the files we need.
    """
    if subset == "sample-10BT":
        return "sample/10BT/*.parquet"
    if subset == "sample-100BT":
        return "sample/100BT/*.parquet"
    if subset == "sample-350BT":
        return "sample/350BT/*.parquet"
    if subset.startswith("CC-MAIN-"):
        return f"data/{subset}/*.parquet"
    raise ValueError(
        f"unsupported subset {subset!r}; use sample-10BT, sample-100BT, "
        "sample-350BT, or a CC-MAIN-* dump name"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stream FineWeb-Edu to nanoGPT-style .bin files.")
    p.add_argument(
        "--target-tokens",
        type=int,
        default=2_500_000_000,
        help="stop after this many tokens total (train+val); default 2.5B",
    )
    p.add_argument("--val-frac", type=float, default=0.005, help="per-document val probability")
    p.add_argument("--seed", type=int, default=42, help="reproducible train/val routing")
    p.add_argument("--subset", type=str, default="sample-10BT", help="fineweb-edu config name")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--flush-tokens", type=int, default=1_000_000, help="buffered write chunk size")
    p.add_argument("--max-docs", type=int, default=0, help="debug: stop after N docs (0=all)")
    p.add_argument("--skip-verify", action="store_true", help="skip post-run token/decode checks")
    p.add_argument(
        "--parquet-dir",
        type=Path,
        default=None,
        help="local parquet cache (default: <output-dir>/parquet_cache/<subset>)",
    )
    p.add_argument(
        "--skip-download",
        action="store_true",
        help="use existing files in --parquet-dir (fail if incomplete)",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="continue from checkpoint after an interrupted run",
    )
    return p.parse_args()


def route_to_val(doc_idx: int, seed: int, val_frac: float) -> bool:
    """Deterministic, decorrelated train/val routing via hashing.

    Using a hash (instead of seed ^ doc_idx as the RNG seed) avoids near-identical
    seeds for consecutive documents, which can produce weakly-correlated first draws.
    """
    h = hashlib.md5(f"{seed}:{doc_idx}".encode()).digest()
    u = int.from_bytes(h[:8], "big") / 2**64
    return u < val_frac


def checkpoint_path(out: Path) -> Path:
    return out / ".prepare_data_checkpoint.json"


def save_checkpoint(
    path: Path,
    *,
    subset: str,
    seed: int,
    target_tokens: int,
    val_frac: float,
    doc_idx: int,
    total_tokens: int,
    train_count: int,
    val_count: int,
) -> None:
    payload = {
        "subset": subset,
        "seed": seed,
        "target_tokens": target_tokens,
        "val_frac": val_frac,
        "doc_idx": doc_idx,
        "total_tokens": total_tokens,
        "train_count": train_count,
        "val_count": val_count,
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_checkpoint(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def list_parquet_relpaths(data_glob: str) -> list[str]:
    from huggingface_hub import HfApi

    prefix = data_glob.split("*", 1)[0].rstrip("/")
    api = HfApi(endpoint=os.environ.get("HF_ENDPOINT"))
    files = [
        item.path
        for item in api.list_repo_tree(
            "HuggingFaceFW/fineweb-edu",
            repo_type="dataset",
            recursive=True,
            path_in_repo=prefix,
        )
        if item.path.endswith(".parquet")
    ]
    if not files:
        raise RuntimeError(f"no parquet files found for glob {data_glob!r}")
    return sorted(files)


def download_parquet_subset(data_glob: str, cache_dir: Path, skip_download: bool) -> Path:
    """Download subset parquet files once; tokenization then reads local disk only."""
    from huggingface_hub import hf_hub_download

    rel_paths = list_parquet_relpaths(data_glob)
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"parquet files: {len(rel_paths)} -> {cache_dir}")

    missing: list[str] = []
    for rel in rel_paths:
        dest = cache_dir / rel
        if dest.exists() and dest.stat().st_size > 0:
            continue
        missing.append(rel)

    if skip_download:
        if missing:
            raise FileNotFoundError(
                f"--skip-download set but {len(missing)} parquet file(s) missing under {cache_dir}; "
                f"first missing: {missing[0]}"
            )
        print("parquet cache complete (skip-download)")
        return cache_dir

    if not missing:
        print("parquet cache complete")
        return cache_dir

    print(f"downloading {len(missing)} parquet file(s)...")
    max_attempts = 8
    for rel in tqdm(missing, desc="download", unit="file"):
        for attempt in range(1, max_attempts + 1):
            try:
                hf_hub_download(
                    repo_id="HuggingFaceFW/fineweb-edu",
                    filename=rel,
                    repo_type="dataset",
                    local_dir=str(cache_dir),
                )
                dest = cache_dir / rel
                if not dest.exists() or dest.stat().st_size == 0:
                    raise OSError(f"download finished but file missing/empty: {dest}")
                break
            except Exception as exc:
                if attempt >= max_attempts:
                    raise RuntimeError(
                        f"failed to download {rel} after {max_attempts} attempts"
                    ) from exc
                wait = min(120, 2**attempt)
                tqdm.write(
                    f"WARN: {rel} attempt {attempt}/{max_attempts} failed ({exc}); "
                    f"retry in {wait}s"
                )
                time.sleep(wait)
    print("parquet download complete")
    return cache_dir


class TokenWriter:
    """Append uint16 token ids to a binary file with buffered, vectorized writes."""

    def __init__(
        self,
        path: Path,
        flush_tokens: int,
        *,
        mode: str = "wb",
        initial_count: int = 0,
    ) -> None:
        self.path = path
        self.flush_tokens = flush_tokens
        self.buffer: list[np.ndarray] = []
        self.buffered = 0   # tokens currently held in buffer
        self.count = initial_count
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, mode)

    def write(self, tokens: list[int]) -> None:
        # Receive into int64 first so out-of-range ids do NOT silently wrap.
        arr = np.asarray(tokens, dtype=np.int64)
        if arr.size:
            lo = int(arr.min())
            hi = int(arr.max())
            if lo < 0 or hi > UINT16_MAX:
                raise ValueError(
                    f"token id out of uint16 range (min={lo}, max={hi}); "
                    "data would be corrupted by silent wrap-around"
                )
            arr = arr.astype(np.uint16)
            self.buffer.append(arr)
            self.buffered += arr.size
            self.count += arr.size
            if self.buffered >= self.flush_tokens:
                self._flush()

    def _flush(self) -> None:
        if not self.buffer:
            return
        np.concatenate(self.buffer).tofile(self._fh)
        self.buffer.clear()
        self.buffered = 0

    def close(self) -> None:
        self._flush()
        self._fh.close()


def count_tokens(path: Path) -> int:
    return path.stat().st_size // 2


def verify_outputs(
    train_path: Path,
    val_path: Path,
    enc: tiktoken.Encoding,
    target_tokens: int,
    val_frac: float,
) -> None:
    train_n = count_tokens(train_path)
    val_n = count_tokens(val_path)
    total = train_n + val_n

    print(f"train tokens: {train_n:,}  ({train_path.stat().st_size / 1e9:.3f} GB)")
    print(f"val tokens:   {val_n:,}  ({val_path.stat().st_size / 1e9:.3f} GB)")
    print(f"total tokens: {total:,}")

    lo = int(target_tokens * 0.95)
    hi = int(target_tokens * 1.05)
    if not (lo <= total <= hi):
        print(f"WARN: total tokens outside ±5% of target ({target_tokens:,})")

    expected_val_ratio = val_n / total if total else 0.0
    print(f"val ratio: {expected_val_ratio:.4f} (target ~{val_frac:.4f})")

    rng = np.random.default_rng(0)
    for name, path in ("train", train_path), ("val", val_path):
        n = count_tokens(path)
        if n < 256:
            print(f"skip decode sample for {name}: too few tokens")
            continue
        mm = np.memmap(path, dtype=np.uint16, mode="r")
        start = int(rng.integers(0, n - 256))
        sample = mm[start : start + 256].astype(np.int64).tolist()
        text = enc.decode(sample)
        preview = text[:400].replace("\n", "\\n")
        print(f"\n--- decode sample ({name}, offset={start}) ---\n{preview}\n---")

    print("OK: prepare_data verify")


def main() -> None:
    args = parse_args()
    # Default hub timeout (10s) is too short for multi-GB parquet shards on mirrors.
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "300")
    out = args.output_dir.resolve()
    train_path = out / "train.bin"
    val_path = out / "val.bin"
    ckpt_path = checkpoint_path(out)

    hf_endpoint = os.environ.get("HF_ENDPOINT", "(default)")
    print(f"HF_ENDPOINT={hf_endpoint}")
    print(
        f"subset={args.subset} target_tokens={args.target_tokens:,} "
        f"val_frac={args.val_frac} seed={args.seed}"
    )
    print(f"output: {train_path} , {val_path}")

    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token

    data_glob = subset_to_data_glob(args.subset)
    parquet_dir = (args.parquet_dir or (out / "parquet_cache" / args.subset)).resolve()
    print(f"data_glob={data_glob}")
    download_parquet_subset(data_glob, parquet_dir, skip_download=args.skip_download)

    local_glob = str(parquet_dir / data_glob)
    print(f"local_glob={local_glob}")
    ds = load_dataset(
        "parquet",
        data_files={"train": local_glob},
        split="train",
        streaming=True,
    )

    total_tokens = 0
    doc_idx = 0
    skip_docs = 0
    writer_mode = "wb"
    train_initial = 0
    val_initial = 0
    if args.resume:
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"--resume requested but checkpoint not found: {ckpt_path}. "
                "Restart without --resume, or delete partial .bin files first."
            )
        ckpt = load_checkpoint(ckpt_path)
        for key in ("subset", "seed", "target_tokens", "val_frac"):
            if ckpt.get(key) != getattr(args, key):
                raise ValueError(
                    f"checkpoint {key}={ckpt.get(key)!r} does not match "
                    f"current run ({getattr(args, key)!r})"
                )
        doc_idx = int(ckpt["doc_idx"])
        total_tokens = int(ckpt["total_tokens"])
        skip_docs = doc_idx
        writer_mode = "ab"
        train_initial = int(ckpt["train_count"])
        val_initial = int(ckpt["val_count"])
        print(
            f"resume: doc_idx={doc_idx:,} total_tokens={total_tokens:,} "
            f"(train={train_initial:,}, val={val_initial:,})"
        )
    elif train_path.exists() or val_path.exists():
        print(
            "WARN: existing .bin files found but --resume not set; "
            "output will be overwritten. Use --resume if continuing a prior run."
        )

    train_w = TokenWriter(
        train_path,
        args.flush_tokens,
        mode=writer_mode,
        initial_count=train_initial,
    )
    val_w = TokenWriter(
        val_path,
        args.flush_tokens,
        mode=writer_mode,
        initial_count=val_initial,
    )

    pbar = tqdm(desc="tokenizing", unit=" tok", unit_scale=True, initial=total_tokens)
    checkpoint_every = 10_000

    try:
        for row in ds:
            if skip_docs:
                skip_docs -= 1
                continue
            if args.max_docs and doc_idx >= args.max_docs:
                break
            if total_tokens >= args.target_tokens:
                break

            text = row.get("text") or row.get("content") or ""
            if not text.strip():
                doc_idx += 1
                continue

            tokens = enc.encode_ordinary(text)
            if not tokens:          # skip docs that encode to nothing (before adding eot)
                doc_idx += 1
                continue
            tokens.append(eot)

            remaining = args.target_tokens - total_tokens
            if len(tokens) > remaining:
                tokens = tokens[:remaining]

            writer = val_w if route_to_val(doc_idx, args.seed, args.val_frac) else train_w
            writer.write(tokens)
            total_tokens += len(tokens)
            pbar.update(len(tokens))
            doc_idx += 1

            if doc_idx % checkpoint_every == 0:
                save_checkpoint(
                    ckpt_path,
                    subset=args.subset,
                    seed=args.seed,
                    target_tokens=args.target_tokens,
                    val_frac=args.val_frac,
                    doc_idx=doc_idx,
                    total_tokens=total_tokens,
                    train_count=train_w.count,
                    val_count=val_w.count,
                )
    finally:
        pbar.close()
        train_w.close()
        val_w.close()

    print(f"documents processed: {doc_idx:,}")
    print(f"train tokens written: {train_w.count:,}")
    print(f"val tokens written:   {val_w.count:,}")

    if total_tokens >= args.target_tokens:
        if ckpt_path.exists():
            ckpt_path.unlink()
        if not args.skip_verify:
            verify_outputs(train_path, val_path, enc, args.target_tokens, args.val_frac)
        # datasets/pyarrow streaming can abort on normal interpreter shutdown.
        os._exit(0)

    save_checkpoint(
        ckpt_path,
        subset=args.subset,
        seed=args.seed,
        target_tokens=args.target_tokens,
        val_frac=args.val_frac,
        doc_idx=doc_idx,
        total_tokens=total_tokens,
        train_count=train_w.count,
        val_count=val_w.count,
    )
    print(f"WARN: stopped early at {total_tokens:,} tokens; checkpoint saved to {ckpt_path}")
    print("Re-run with --resume after fixing the issue (or wait for download to finish).")
    os._exit(1)


if __name__ == "__main__":
    main()
