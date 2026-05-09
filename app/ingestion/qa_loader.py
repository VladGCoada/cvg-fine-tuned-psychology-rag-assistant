"""Q&A dataset loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterator, Union

from app.ingestion.loaders import load_records, normalize_qa_record


def load_qa_records(path: Union[str, Path]) -> Iterator[Dict[str, Any]]:
    for record in load_records(path):
        yield normalize_qa_record(record)


__all__ = ["load_qa_records"]
