#!/usr/bin/env python3
"""PT-B: convert raw downloaded JSONL into unified conversation JSONL."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parent / "_path.py"))

from src.sft_convert import convert_apigen_messages, convert_chat_messages

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "sft" / "raw"
OUT_DIR = PROJECT_ROOT / "data" / "sft" / "converted"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert raw SFT JSONL to conversation JSONL.")
    p.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    p.add_argument("--output-dir", type=Path, default=OUT_DIR)
    return p.parse_args()


def convert_file(
    in_path: Path,
    out_path: Path,
    *,
    kind: str,
) -> dict[str, int]:
    stats = {"read": 0, "written": 0, "skipped": 0}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with in_path.open(encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            stats["read"] += 1
            row = json.loads(line)
            messages = row.get("messages")
            if not messages:
                stats["skipped"] += 1
                continue
            if kind == "chat":
                conversation = convert_chat_messages(messages)
            else:
                conversation = convert_apigen_messages(messages)
            if conversation is None:
                stats["skipped"] += 1
                continue
            fout.write(
                json.dumps(
                    {
                        "source_dataset": row.get("dataset", kind),
                        "conversation": conversation,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            stats["written"] += 1
    return stats


def main() -> None:
    args = parse_args()
    raw_dir = args.raw_dir.resolve()
    out_dir = args.output_dir.resolve()

    jobs = [
        ("smol_smoltalk_train.jsonl", "chat_train_smoltalk.jsonl", "chat"),
        ("smol_smoltalk_val.jsonl", "chat_val_smoltalk.jsonl", "chat"),
        ("smol_constraints_train.jsonl", "chat_train_constraints.jsonl", "chat"),
        ("smol_constraints_val.jsonl", "chat_val_constraints.jsonl", "chat"),
        ("apigen_80k_train.jsonl", "tools_train.jsonl", "tools"),
        ("apigen_80k_val.jsonl", "tools_val.jsonl", "tools"),
    ]

    manifest: dict = {"files": []}
    for in_name, out_name, kind in jobs:
        in_path = raw_dir / in_name
        out_path = out_dir / out_name
        if not in_path.exists():
            raise FileNotFoundError(in_path)
        stats = convert_file(in_path, out_path, kind=kind)
        print(f"{in_name} -> {out_name}: {stats}")
        manifest["files"].append({"input": str(in_path), "output": str(out_path), **stats})

    # merged chat files for PT-C
    for split in ("train", "val"):
        parts = [out_dir / f"chat_{split}_smoltalk.jsonl", out_dir / f"chat_{split}_constraints.jsonl"]
        merged = out_dir / f"chat_{split}.jsonl"
        n = 0
        with merged.open("w", encoding="utf-8") as fout:
            for part in parts:
                with part.open(encoding="utf-8") as fin:
                    for line in fin:
                        fout.write(line)
                        n += 1
        print(f"merged chat_{split}.jsonl: {n} rows")
        manifest[f"chat_{split}"] = {"path": str(merged), "rows": n}

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"manifest -> {out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
