#!/usr/bin/env python3
"""Normalize chat-style psychology Q&A JSONL into train/validation JSONL files."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
            if isinstance(row, dict):
                yield row


def message_content(message: Mapping[str, Any]) -> str:
    return str(message.get("content") or "").strip()


def normalize_record(row: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    messages = row.get("messages")
    if isinstance(messages, list):
        normalized: List[Dict[str, str]] = []
        for item in messages:
            if not isinstance(item, Mapping):
                continue
            role = str(item.get("role") or "").strip()
            content = message_content(item)
            if role in {"system", "user", "assistant"} and content:
                normalized.append({"role": role, "content": content})
        if any(m["role"] == "user" for m in normalized) and any(m["role"] == "assistant" for m in normalized):
            return {"messages": normalized}

    question = str(row.get("question") or row.get("q") or row.get("prompt") or "").strip()
    answer = str(row.get("answer") or row.get("a") or row.get("response") or row.get("completion") or "").strip()
    if not question or not answer:
        return None
    return {
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare Qwen SFT JSONL files.")
    parser.add_argument("--input", default="merged_cleaned_dataset_Q&A.jsonl")
    parser.add_argument("--output-dir", default="training/data/qwen_sft")
    parser.add_argument("--validation-ratio", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    rows = [item for item in (normalize_record(row) for row in read_jsonl(Path(args.input))) if item]
    if not rows:
        raise SystemExit("No trainable records found.")

    random.Random(args.seed).shuffle(rows)
    val_count = max(1, int(len(rows) * args.validation_ratio)) if len(rows) > 10 else 0
    valid_rows = rows[:val_count]
    train_rows = rows[val_count:]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, split_rows in {"train": train_rows, "validation": valid_rows}.items():
        with (output_dir / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for row in split_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(json.dumps({"train": len(train_rows), "validation": len(valid_rows), "output_dir": str(output_dir)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
