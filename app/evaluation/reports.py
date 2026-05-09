"""Evaluation report formatting."""

from dataclasses import asdict
from typing import Any, Dict

from psychology_rag_monolith import EvalResult


def result_to_report(result: EvalResult) -> Dict[str, Any]:
    return asdict(result)


__all__ = ["result_to_report"]
