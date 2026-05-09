"""Metric helpers."""

from typing import Iterable


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


__all__ = ["mean"]
