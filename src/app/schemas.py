"""Pydantic schemas shared across RAG prep, evaluators, comparator, and FastAPI."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class CorpusChunk(BaseModel):
    doc_id: str
    section: str
    chunk_id: str
    text: str
    source_file: str


class QASample(BaseModel):
    id: str
    question: str
    answerable: bool
    reference_answer: str = ""
    gold_doc_ids: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class EnrichedSample(QASample):
    context: str
    retrieved_doc_ids: list[str]
    retrieved_chunks: list[dict[str, str]]
    retrieval_method: str
    retrieval_latency_ms: float


class MetricScores(BaseModel):
    factual_correctness_mean: float | None = None
    groundedness_mean: float | None = None
    citation_validity_rate: float = 0.0
    citation_precision: float = 0.0
    citation_recall: float = 0.0
    hallucinated_citation_rate: float = 0.0
    refusal_recall: float = 0.0
    false_refusal_rate: float = 0.0
    exact_match: float | None = None
    avg_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    avg_total_tokens: float = 0.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    judge_error_count: int = 0
    num_samples: int = 0


class RunReport(BaseModel):
    run_id: str
    timestamp: str
    config_name: str
    dataset_sha256: str
    model: str
    task_name: str
    rag_method: str = "bm25"
    git_sha: str = "unknown"
    scores: MetricScores
    per_sample: list[dict[str, Any]] = Field(default_factory=list)
    stage_latency_ms: dict[str, float] = Field(default_factory=dict)


class GateCheck(BaseModel):
    metric: str
    rule: str
    baseline: float | None = None
    candidate: float | None = None
    delta: float | None = None
    threshold: float
    passed: bool
    message: str


class GateResult(BaseModel):
    passed: bool
    baseline_run_id: str | None = None
    candidate_run_id: str | None = None
    checks: list[GateCheck] = Field(default_factory=list)
    markdown_report: str = ""
