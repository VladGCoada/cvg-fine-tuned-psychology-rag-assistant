"""Batch helpers for embedding providers."""

from typing import List, Sequence

from psychology_rag_monolith import EmbeddingProvider, batched


class EmbeddingBatcher:
    def __init__(self, embedder: EmbeddingProvider, batch_size: int = 64):
        self.embedder = embedder
        self.batch_size = max(1, int(batch_size))

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        vectors: List[List[float]] = []
        for group in batched(list(texts), self.batch_size):
            vectors.extend(self.embedder.embed_texts(group))
        return vectors


__all__ = ["EmbeddingBatcher"]
