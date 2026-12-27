"""Lightweight statistical helpers (Wilson 95% CI & mean confidence intervals)."""

from __future__ import annotations

import math


def wilson_ci_95(successes: int, total: int) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval (low, high) for a proportion."""
    if total <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def mean_ci_95(values: list[float]) -> tuple[float, float]:
    """Return approximate 95% confidence interval for a sample mean."""
    n = len(values)
    if n == 0:
        return (0.0, 0.0)
    mean = sum(values) / n
    if n == 1:
        return (round(mean, 4), round(mean, 4))
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    se = math.sqrt(var / n)
    margin = 1.96 * se
    return (round(max(0.0, mean - margin), 4), round(min(1.0, mean + margin), 4))
