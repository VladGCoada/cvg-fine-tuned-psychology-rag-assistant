"""Q&A fast-lane routing helpers."""

from typing import Sequence

from psychology_rag_monolith import DEFAULT_QA_THRESHOLD, RetrievalHit


def should_use_qa_fast_lane(hits: Sequence[RetrievalHit], threshold: float = DEFAULT_QA_THRESHOLD) -> bool:
    return max((hit.score for hit in hits if hit.kind == "qa"), default=0.0) >= threshold


__all__ = ["should_use_qa_fast_lane"]
