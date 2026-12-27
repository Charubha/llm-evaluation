"""Inline [doc_id#sec] citation accuracy & lexical claim-support evaluator.

Verifies:
1. Cited IDs exist in the retrieved context chunks (no hallucinated IDs).
2. Citation precision/recall against gold_doc_ids for answerable samples.
3. Lexical claim-support score comparing the answer against cited passage text.
"""

from __future__ import annotations

import re
from typing import Any

CITATION_RE = re.compile(r"\[([a-z0-9_]+#[a-z0-9_-]+)\]", re.IGNORECASE)
WORD_RE = re.compile(r"[a-z0-9]{2,}")
STOP = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
        "have", "has", "not", "can", "will", "your", "when", "only", "must", "use",
    }
)


def extract_citations(text: str) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for match in CITATION_RE.findall(text or ""):
        cid = match.lower()
        if cid not in seen:
            seen.add(cid)
            ordered.append(cid)
    return ordered


def _content_tokens(text: str) -> set[str]:
    cleaned = CITATION_RE.sub(" ", (text or "").lower())
    return {t for t in WORD_RE.findall(cleaned) if t not in STOP}


def compute_citation_support(
    answer: str,
    valid_ids: list[str],
    chunk_text_map: dict[str, str] | None,
) -> float | None:
    """Measure fraction of answer content tokens grounded in the cited passage(s)."""
    if not valid_ids or not chunk_text_map:
        return None
    ans_tokens = _content_tokens(answer)
    if not ans_tokens:
        return None
    cited_tokens: set[str] = set()
    for cid in valid_ids:
        cited_tokens |= _content_tokens(chunk_text_map.get(cid.lower(), ""))
    if not cited_tokens:
        return 0.0
    return round(len(ans_tokens & cited_tokens) / len(ans_tokens), 4)


def score_citation_sample(
    answer: str,
    retrieved_doc_ids: list[str],
    gold_doc_ids: list[str],
    answerable: bool,
    chunk_text_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    cited = extract_citations(answer)
    retrieved_set = {cid.lower() for cid in retrieved_doc_ids}
    gold_set = {cid.lower() for cid in gold_doc_ids}

    if not cited:
        return {
            "cited_ids": [],
            "valid_ids": [],
            "hallucinated_ids": [],
            "citation_validity": 1.0 if not answerable else 0.0,
            "citation_precision": None if not answerable else 0.0,
            "citation_recall": None if not answerable else 0.0,
            "citation_support": None,
            "has_hallucinated_citation": False,
        }

    valid = [cid for cid in cited if cid in retrieved_set]
    hallucinated = [cid for cid in cited if cid not in retrieved_set]
    validity = len(valid) / len(cited)
    support = compute_citation_support(answer, valid, chunk_text_map)

    if not answerable:
        return {
            "cited_ids": cited,
            "valid_ids": valid,
            "hallucinated_ids": hallucinated,
            "citation_validity": round(validity, 4),
            "citation_precision": None,
            "citation_recall": None,
            "citation_support": support,
            "has_hallucinated_citation": bool(hallucinated),
        }

    hits = len(set(cited) & gold_set)
    precision = hits / len(cited)
    recall = (hits / len(gold_set)) if gold_set else 1.0
    return {
        "cited_ids": cited,
        "valid_ids": valid,
        "hallucinated_ids": hallucinated,
        "citation_validity": round(validity, 4),
        "citation_precision": round(precision, 4),
        "citation_recall": round(recall, 4),
        "citation_support": support,
        "has_hallucinated_citation": bool(hallucinated),
    }


def aggregate_citation_metrics(per_sample: list[dict[str, Any]]) -> dict[str, float]:
    if not per_sample:
        return {
            "citation_validity_rate": 0.0,
            "citation_precision": 0.0,
            "citation_recall": 0.0,
            "hallucinated_citation_rate": 0.0,
        }
    validities = [row["citation_validity"] for row in per_sample]
    precisions = [row["citation_precision"] for row in per_sample if row["citation_precision"] is not None]
    recalls = [row["citation_recall"] for row in per_sample if row["citation_recall"] is not None]
    hallucinated = sum(1 for row in per_sample if row["has_hallucinated_citation"])
    return {
        "citation_validity_rate": round(sum(validities) / len(validities), 4),
        "citation_precision": round(sum(precisions) / len(precisions), 4) if precisions else 0.0,
        "citation_recall": round(sum(recalls) / len(recalls), 4) if recalls else 0.0,
        "hallucinated_citation_rate": round(hallucinated / len(per_sample), 4),
    }
