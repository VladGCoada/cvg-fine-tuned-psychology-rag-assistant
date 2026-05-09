"""Dataset loaders for JSONL, JSON arrays, CSV, and plain text."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Union

from psychology_rag_monolith import normalize_multiline, normalize_text, read_jsonl


PathLike = Union[str, Path]


def resolve_dataset_path(path: PathLike) -> Path:
    p = Path(path)
    if p.exists():
        return p
    if p.suffix.lower() == ".json":
        jsonl = p.with_suffix(".jsonl")
        if jsonl.exists():
            return jsonl
    if p.suffix.lower() == ".jsonl":
        json_path = p.with_suffix(".json")
        if json_path.exists():
            return json_path
    raise FileNotFoundError(str(path))


def load_records(path: PathLike) -> Iterator[Dict[str, Any]]:
    p = resolve_dataset_path(path)
    suffix = p.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        yield from read_jsonl(p)
        return
    if suffix == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, list):
            for row in data:
                if isinstance(row, Mapping):
                    yield dict(row)
            return
        if isinstance(data, Mapping):
            rows = data.get("rows") or data.get("data") or data.get("items")
            if isinstance(rows, list):
                for row in rows:
                    if isinstance(row, Mapping):
                        yield dict(row)
                return
            yield dict(data)
            return
        raise ValueError(f"Unsupported JSON dataset shape in {p}")
    if suffix == ".csv":
        with p.open("r", encoding="utf-8", newline="") as handle:
            yield from csv.DictReader(handle)
        return
    if suffix in {".txt", ".md"}:
        yield {"text": p.read_text(encoding="utf-8"), "title": p.stem, "source_path": str(p)}
        return
    raise ValueError(f"Unsupported dataset file type: {p.suffix}")


def normalize_qa_record(record: Mapping[str, Any]) -> Dict[str, Any]:
    if "messages" in record and isinstance(record["messages"], list):
        question = ""
        answer = ""
        for message in record["messages"]:
            if not isinstance(message, Mapping):
                continue
            role = message.get("role")
            content = normalize_multiline(message.get("content", ""))
            if role == "user" and content:
                question = content
            elif role == "assistant" and content:
                answer = content
        normalized = dict(record)
        normalized.pop("messages", None)
        normalized.setdefault("question", question)
        normalized.setdefault("answer", answer)
        normalized.setdefault("metadata", {"source_format": "chat_messages"})
        return normalized
    normalized = dict(record)
    if "prompt" in normalized and "question" not in normalized:
        normalized["question"] = normalize_text(normalized["prompt"])
    if "completion" in normalized and "answer" not in normalized:
        normalized["answer"] = normalize_multiline(normalized["completion"])
    return normalized
