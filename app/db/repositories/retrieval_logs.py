"""Retrieval log repository."""

from typing import Any, Mapping

from psychology_rag_monolith import Store


class RetrievalLogRepository:
    def __init__(self, store: Store):
        self.store = store

    def save(self, row: Mapping[str, Any]) -> None:
        self.store.log_retrieval(row)


__all__ = ["RetrievalLogRepository"]
