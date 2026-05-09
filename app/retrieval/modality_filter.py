"""Modality filtering helpers."""

from typing import Iterable, List, Optional

from psychology_rag_monolith import RetrievalHit, infer_modality


def filter_hits_by_modality(hits: Iterable[RetrievalHit], modality: Optional[str]) -> List[RetrievalHit]:
    if not modality:
        return list(hits)
    return [hit for hit in hits if hit.modality == modality or infer_modality(hit.text) == modality]


__all__ = ["filter_hits_by_modality"]
