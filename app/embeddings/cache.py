"""In-memory embedding cache."""

from typing import Dict, List

from psychology_rag_monolith import EmbeddingProvider, content_hash


class EmbeddingCache:
    def __init__(self, embedder: EmbeddingProvider):
        self.embedder = embedder
        self._cache: Dict[str, List[float]] = {}

    def embed_text(self, text: str) -> List[float]:
        key = content_hash(text)
        if key not in self._cache:
            self._cache[key] = self.embedder.embed_text(text)
        return self._cache[key]

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        return [self.embed_text(text) for text in texts]

    def clear(self) -> None:
        self._cache.clear()


__all__ = ["EmbeddingCache"]
