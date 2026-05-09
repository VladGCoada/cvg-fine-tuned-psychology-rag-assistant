"""Answer evaluation helpers."""

from dataclasses import dataclass
from typing import Dict


@dataclass
class AnswerQuality:
    grounded: bool
    has_citations: bool
    answer_chars: int

    def as_metrics(self) -> Dict[str, float]:
        return {
            "grounded": 1.0 if self.grounded else 0.0,
            "has_citations": 1.0 if self.has_citations else 0.0,
            "answer_chars": float(self.answer_chars),
        }


__all__ = ["AnswerQuality"]
