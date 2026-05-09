"""Ingestion service facade."""

from __future__ import annotations

from pathlib import Path
from typing import Union

from app.ingestion.pipeline import IngestionPipeline


class IngestService:
    def __init__(self, pipeline: IngestionPipeline):
        self.pipeline = pipeline

    def ingest_file(self, path: Union[str, Path], kind: str, embed: bool = True) -> int:
        if kind in {"books", "book", "plain_book"}:
            return self.pipeline.ingest_book_file(path, embed=embed)
        if kind in {"qa", "qna", "qa_pairs"}:
            return self.pipeline.ingest_qa_file(path, embed=embed)
        if kind in {"chunks", "chunk"}:
            return self.pipeline.ingest_chunks_file(path, embed=embed)
        raise ValueError("kind must be books, qa, or chunks")


__all__ = ["IngestService"]
