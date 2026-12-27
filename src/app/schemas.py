"""Pydantic schemas shared across RAG prep, evaluators, comparator, API, and UI."""

from __future__ import annotations

from typing import Any, Literal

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
    empty_response_rate: float = 0.0
    empty_response_count: int = 0
    exact_match: float | None = None
    # Honest latency split: BM25 retrieval vs actual LLM HTTP generation (None if harness omitted it)
    avg_retrieval_latency_ms: float = 0.0
    p95_retrieval_latency_ms: float = 0.0
    avg_latency_ms: float | None = None
    p95_latency_ms: float | None = None
    # Token accounting split (candidate vs judge)
    avg_total_tokens: float = 0.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    judge_prompt_tokens: int = 0
    judge_completion_tokens: int = 0
    candidate_tokens_recorded: bool = False
    judge_error_count: int = 0
    judge_error_rate: float = 0.0
    judge_backend: str = "disabled"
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


class ProviderModelsRequest(BaseModel):
    provider: str = "inferway"
    api_key: str | None = None
    base_url: str | None = None


class JudgeTarget(BaseModel):
    provider: str = "inferway"
    model: str | None = None
    api_key: str | None = None
    base_url: str | None = None


class BenchmarkTarget(BaseModel):
    label: str | None = Field(default=None, max_length=64)
    provider: str = "inferway"
    model: str = Field(..., min_length=1, max_length=160)
    api_key: str | None = None
    base_url: str | None = None
    prompt_version: Literal["v1", "v2"] = "v2"
    rag_method: Literal["bm25", "tfidf"] = "bm25"
    top_k: int = Field(default=3, ge=1, le=8)
    max_tokens: int = Field(default=1024, ge=64, le=4096)
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)


class BenchmarkRequest(BaseModel):
    targets: list[BenchmarkTarget] = Field(..., min_length=1, max_length=6)
    dataset: Literal["dev_smoke", "golden_v1"] = "dev_smoke"
    limit: int | None = Field(default=None, ge=1, le=30)
    run_judge: bool = True
    judge: JudgeTarget | None = None


class InferRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    provider: str = "inferway"
    api_key: str | None = None
    base_url: str | None = None
    rag_method: Literal["bm25", "tfidf"] = "bm25"
    top_k: int = Field(default=3, ge=1, le=8)
    prompt_version: Literal["v1", "v2"] = "v2"
    max_tokens: int = Field(default=1024, ge=64, le=4096)
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    model: str | None = None
    run_judge: bool = False
    judge: JudgeTarget | None = None


class InferResponse(BaseModel):
    question: str
    answer: str
    status: Literal["answered", "refused", "empty_truncated"]
    finish_reason: str | None = None
    provider: str = "inferway"
    model: str
    prompt_version: str
    rag_method: str
    top_k: int
    cited_ids: list[str]
    valid_ids: list[str]
    hallucinated_ids: list[str]
    retrieved_chunks: list[dict[str, Any]]
    retrieval_latency_ms: float
    generation_latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    groundedness: float | None = None
    judge_backend: str = "disabled"
    judge_error: str | None = None
