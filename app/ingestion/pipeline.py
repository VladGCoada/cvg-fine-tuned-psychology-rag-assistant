"""High-level ingestion pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

from psychology_rag_monolith import (
    Chunk,
    Document,
    EmbeddingProvider,
    IngestionPipeline as MonolithIngestionPipeline,
    Store,
    content_hash,
    estimate_tokens,
    infer_modality,
    stable_id,
)

from app.embeddings.batcher import EmbeddingBatcher
from app.ingestion.book_loader import load_books
from app.ingestion.qa_loader import load_qa_records


class IngestionPipeline(MonolithIngestionPipeline):
    """Dataset-aware pipeline used by the modular app."""

    def __init__(self, store: Store, embedder: EmbeddingProvider, embedding_batch_size: int = 64):
        super().__init__(store, embedder)
        self.embedding_batch_size = embedding_batch_size

    def ingest_qa_file(self, path: Union[str, Path], embed: bool = True) -> int:
        count = 0
        for record in load_qa_records(path):
            self.ingest_qa_record(record, embed=embed)
            count += 1
        return count

    def ingest_book_file(self, path: Union[str, Path], embed: bool = True) -> int:
        chunk_count = 0
        batcher = EmbeddingBatcher(self.embedder, self.embedding_batch_size)
        for book in load_books(path):
            doc = Document(
                id=stable_id("doc", book.title, book.author, book.year, book.source_path),
                title=book.title,
                author=book.author,
                year=book.year,
                source_path=book.source_path,
                modality=book.modality,
                metadata={**book.metadata, "format": "book_dataset"},
            )
            self.documents.save(doc)
            texts = self.chunker.split(book.text)
            embeddings = batcher.embed_texts(texts) if embed and texts else [None] * len(texts)
            for idx, text in enumerate(texts):
                chunk = Chunk(
                    id=stable_id("chunk", doc.id, idx, text[:200]),
                    document_id=doc.id,
                    chunk_index=idx,
                    text=text,
                    modality=infer_modality(text, doc.modality),
                    embedding=embeddings[idx] if embeddings else None,
                    token_count=estimate_tokens(text),
                    content_hash=content_hash(text),
                    metadata={"source_file": book.source_path, "record_title": book.title},
                )
                self.chunks.save(chunk)
                chunk_count += 1
        return chunk_count

    def ingest_books_file(self, path: Union[str, Path], embed: bool = True) -> int:
        return self.ingest_book_file(path, embed=embed)


__all__ = ["IngestionPipeline"]
