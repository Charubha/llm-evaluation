"""Prometheus metrics registry for the LLM evaluation framework."""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from app.schemas import GateResult, RunReport

EVAL_LATENCY_SECONDS = Histogram(
    "eval_latency_seconds",
    "Latency of evaluation stages in seconds",
    labelnames=("stage", "config_name", "model"),
    buckets=(0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 120.0),
)

EVAL_TOKENS_TOTAL = Counter(
    "eval_tokens_total",
    "Total tokens consumed across evaluation runs and live inference",
    labelnames=("type", "model"),
)

EVAL_METRIC_SCORE = Gauge(
    "eval_metric_score",
    "Latest evaluation score per metric and configuration",
    labelnames=("metric", "config_name", "model"),
)

EVAL_GATE_FAILURES_TOTAL = Counter(
    "eval_gate_failures_total",
    "Total unique quality gate check failures",
    labelnames=("metric", "config_name"),
)

EVAL_JUDGE_ERRORS_TOTAL = Counter(
    "eval_judge_errors_total",
    "Total LLM judge errors encountered during scoring",
    labelnames=("config_name",),
)

EVAL_INFER_REQUESTS_TOTAL = Counter(
    "eval_infer_requests_total",
    "Total live /infer requests grouped by outcome status and prompt version",
    labelnames=("status", "prompt_version", "rag_method"),
)

_RECORDED_RUN_IDS: set[str] = set()
_RECORDED_GATE_PAIRS: set[tuple[str, str | None]] = set()


def record_run_metrics(report: RunReport) -> None:
    """Update Prometheus gauges and counters idempotently for a finished RunReport."""
    s = report.scores
    labels = {"config_name": report.config_name, "model": report.model}

    numeric_metrics = {
        "factual_correctness_mean": s.factual_correctness_mean,
        "groundedness_mean": s.groundedness_mean,
        "citation_validity_rate": s.citation_validity_rate,
        "citation_precision": s.citation_precision,
        "citation_recall": s.citation_recall,
        "hallucinated_citation_rate": s.hallucinated_citation_rate,
        "refusal_recall": s.refusal_recall,
        "false_refusal_rate": s.false_refusal_rate,
        "empty_response_rate": s.empty_response_rate,
        "exact_match": s.exact_match,
        "avg_retrieval_latency_ms": s.avg_retrieval_latency_ms,
        "p95_retrieval_latency_ms": s.p95_retrieval_latency_ms,
        "avg_latency_ms": s.avg_latency_ms,
        "p95_latency_ms": s.p95_latency_ms,
        "avg_total_tokens": s.avg_total_tokens,
        "judge_error_rate": s.judge_error_rate,
    }
    for name, value in numeric_metrics.items():
        if value is not None:
            EVAL_METRIC_SCORE.labels(metric=name, **labels).set(float(value))

    if report.run_id in _RECORDED_RUN_IDS:
        return
    _RECORDED_RUN_IDS.add(report.run_id)

    for stage, ms in report.stage_latency_ms.items():
        EVAL_LATENCY_SECONDS.labels(stage=stage, **labels).observe(max(0.0, ms / 1000.0))
    if s.total_prompt_tokens > 0:
        EVAL_TOKENS_TOTAL.labels(type="prompt", model=report.model).inc(s.total_prompt_tokens)
    if s.total_completion_tokens > 0:
        EVAL_TOKENS_TOTAL.labels(type="completion", model=report.model).inc(s.total_completion_tokens)
    if s.judge_error_count > 0:
        EVAL_JUDGE_ERRORS_TOTAL.labels(config_name=report.config_name).inc(s.judge_error_count)


def record_gate_result(result: GateResult, config_name: str) -> None:
    """Record gate failures once per unique (candidate_run_id, baseline_run_id) pair."""
    key = (result.candidate_run_id or "", result.baseline_run_id)
    if key in _RECORDED_GATE_PAIRS:
        return
    _RECORDED_GATE_PAIRS.add(key)
    for chk in result.checks:
        if not chk.passed:
            EVAL_GATE_FAILURES_TOTAL.labels(metric=chk.metric, config_name=config_name).inc()


def record_infer_metrics(
    status: str,
    prompt_version: str,
    rag_method: str,
    model: str,
    retrieval_ms: float,
    generation_ms: float,
    prompt_tokens: int,
    completion_tokens: int,
) -> None:
    EVAL_INFER_REQUESTS_TOTAL.labels(
        status=status, prompt_version=prompt_version, rag_method=rag_method
    ).inc()
    EVAL_LATENCY_SECONDS.labels(
        stage="infer_retrieval", config_name=prompt_version, model=model
    ).observe(max(0.0, retrieval_ms / 1000.0))
    EVAL_LATENCY_SECONDS.labels(
        stage="infer_generation", config_name=prompt_version, model=model
    ).observe(max(0.0, generation_ms / 1000.0))
    if prompt_tokens > 0:
        EVAL_TOKENS_TOTAL.labels(type="prompt", model=model).inc(prompt_tokens)
    if completion_tokens > 0:
        EVAL_TOKENS_TOTAL.labels(type="completion", model=model).inc(completion_tokens)


def render_prometheus() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
