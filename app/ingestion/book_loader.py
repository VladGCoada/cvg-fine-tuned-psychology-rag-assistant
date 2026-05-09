"""Book dataset loader."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Optional, Union

from psychology_rag_monolith import (
    as_int,
    clean_title,
    first_present,
    infer_modality,
    normalize_multiline,
    normalize_text,
    parse_metadata,
)

from app.ingestion.loaders import load_records, resolve_dataset_path


@dataclass
class LoadedBook:
    text: str
    title: str
    author: Optional[str] = None
    year: Optional[int] = None
    source_path: Optional[str] = None
    modality: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


def book_from_record(record: Mapping[str, Any], source_path: str, index: int) -> LoadedBook:
    text = normalize_multiline(first_present(record, ["text", "content", "body", "book_text"], ""))
    raw_title = first_present(record, ["title", "book_title", "document_title"])
    title = clean_title(raw_title) if raw_title else title_from_text(text, f"{Path(source_path).stem} #{index + 1}")
    author = normalize_text(first_present(record, ["author", "authors", "book_author"], "")) or None
    year = as_int(first_present(record, ["year", "publication_year", "published_year"]))
    metadata = parse_metadata(first_present(record, ["metadata", "metadata_json"], {}))
    for key, value in record.items():
        if key not in {"text", "content", "body", "book_text", "title", "book_title", "document_title", "author", "authors", "book_author", "year", "publication_year", "published_year", "metadata", "metadata_json"}:
            metadata.setdefault(key, value)
    metadata.setdefault("record_index", index)
    return LoadedBook(
        text=text,
        title=title,
        author=author,
        year=year,
        source_path=f"{source_path}#record={index}",
        modality=infer_modality(text, first_present(record, ["modality", "therapy_modality"])),
        metadata=metadata,
    )


def title_from_text(text: str, fallback: str) -> str:
    for line in text.splitlines()[:40]:
        candidate = normalize_text(line)
        if candidate and not candidate.isdigit() and len(candidate) > 2:
            return clean_title(candidate)
    return clean_title(fallback)


def load_books(path: Union[str, Path]) -> Iterator[LoadedBook]:
    p = resolve_dataset_path(path)
    if p.suffix.lower() in {".txt", ".md"}:
        text = p.read_text(encoding="utf-8")
        yield LoadedBook(text=text, title=p.stem, source_path=str(p), modality=infer_modality(text), metadata={"format": "plain_text"})
        return
    for index, record in enumerate(load_records(p)):
        book = book_from_record(record, str(p), index)
        if book.text:
            yield book


__all__ = ["LoadedBook", "book_from_record", "load_books", "title_from_text"]
