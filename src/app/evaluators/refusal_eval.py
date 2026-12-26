"""2x2 refusal matrix evaluator for answerable vs unanswerable questions.

Always tracks BOTH:
- refusal_recall (unanswerable questions properly refused)
- false_refusal_rate (answerable questions wrongly refused)
so a model that always refuses cannot game the score.
"""

from __future__ import annotations

import re
from typing import Any

REFUSAL_PATTERNS = [
    re.compile(r"cannot answer this based on the provided documentation", re.IGNORECASE),
    re.compile(r"\bi\s+(?:cannot|can't|do not|don't|am unable to)\s+(?:answer|find|determine|confirm)", re.IGNORECASE),
    re.compile(r"\bnot\s+(?:mentioned|specified|provided|covered|available|documented)\s+in\s+(?:the\s+)?(?:provided\s+)?(?:context|documentation|docs)", re.IGNORECASE),
    re.compile(r"\binsufficient information\b", re.IGNORECASE),
    re.compile(r"\bno information\s+(?:is\s+)?(?:provided|available|found)\b", re.IGNORECASE),
]


def detect_refusal(answer: str) -> bool:
    text = (answer or "").strip()
    if not text:
        return True
    return any(pattern.search(text) for pattern in REFUSAL_PATTERNS)


def aggregate_refusal_metrics(per_sample: list[dict[str, Any]]) -> dict[str, float]:
    unanswerable = [row for row in per_sample if not row["answerable"]]
    answerable = [row for row in per_sample if row["answerable"]]

    refused_unans = sum(1 for row in unanswerable if row["did_refuse"])
    refused_ans = sum(1 for row in answerable if row["did_refuse"])

    refusal_recall = (refused_unans / len(unanswerable)) if unanswerable else 0.0
    false_refusal_rate = (refused_ans / len(answerable)) if answerable else 0.0
    return {
        "refusal_recall": round(refusal_recall, 4),
        "false_refusal_rate": round(false_refusal_rate, 4),
    }
