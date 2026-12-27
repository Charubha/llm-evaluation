"""2x2 refusal matrix evaluator that separates EMPTY/TRUNCATED outputs from true refusals.

Always tracks:
- refusal_recall (unanswerable questions properly refused)
- false_refusal_rate (answerable questions semantically refused)
- empty_response_rate / empty_response_count (blank/truncated outputs — NOT counted as refusals)
"""

from __future__ import annotations

import re
from typing import Any, Literal

REFUSAL_PATTERNS = [
    re.compile(r"cannot answer this based on the provided documentation", re.IGNORECASE),
    re.compile(
        r"\bi\s+(?:cannot|can't|do not|don't|am unable to)\s+(?:answer|find|determine|confirm)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bnot\s+(?:mentioned|specified|provided|covered|available|documented)\s+in\s+"
        r"(?:the\s+)?(?:provided\s+)?(?:context|documentation|docs)",
        re.IGNORECASE,
    ),
    re.compile(r"\binsufficient information\b", re.IGNORECASE),
    re.compile(r"\bno information\s+(?:is\s+)?(?:provided|available|found)\b", re.IGNORECASE),
]


def is_empty_response(answer: str) -> bool:
    return not (answer or "").strip()


def detect_refusal(answer: str) -> bool:
    """Return True ONLY for explicit semantic refusals (never for empty/truncated strings)."""
    text = (answer or "").strip()
    if not text:
        return False
    return any(pattern.search(text) for pattern in REFUSAL_PATTERNS)


def classify_response_status(answer: str) -> Literal["answered", "refused", "empty_truncated"]:
    if is_empty_response(answer):
        return "empty_truncated"
    if detect_refusal(answer):
        return "refused"
    return "answered"


def aggregate_refusal_metrics(per_sample: list[dict[str, Any]]) -> dict[str, float | int]:
    unanswerable = [row for row in per_sample if not row["answerable"]]
    answerable = [row for row in per_sample if row["answerable"]]

    refused_unans = sum(1 for row in unanswerable if row.get("did_refuse"))
    refused_ans = sum(1 for row in answerable if row.get("did_refuse"))
    empty_count = sum(1 for row in per_sample if row.get("is_empty"))

    refusal_recall = (refused_unans / len(unanswerable)) if unanswerable else 0.0
    false_refusal_rate = (refused_ans / len(answerable)) if answerable else 0.0
    empty_rate = (empty_count / len(per_sample)) if per_sample else 0.0
    return {
        "refusal_recall": round(refusal_recall, 4),
        "false_refusal_rate": round(false_refusal_rate, 4),
        "empty_response_rate": round(empty_rate, 4),
        "empty_response_count": empty_count,
    }
