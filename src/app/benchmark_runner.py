"""Direct multi-provider BYOK benchmark runner with TRUE latency & token telemetry.

Unlike lm-eval's offline samples_*.jsonl (which omits HTTP latency and candidate tokens),
this runner times every retrieval, generation, and judge call directly and never stores
API keys on disk or in RunReport outputs.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from openai import OpenAI, OpenAIError

from app.evaluators.citation_eval import aggregate_citation_metrics, score_citation_sample
from app.evaluators.ragas_eval import evaluate_factual_and_grounded
from app.evaluators.refusal_eval import (
    aggregate_refusal_metrics,
    classify_response_status,
    detect_refusal,
    is_empty_response,
)
from app.prompts import render_prompt
from app.providers import resolve_provider
from app.rag_prep import (
    build_retriever,
    format_context,
    load_corpus_chunks,
    load_qa_samples,
    sha256_file,
)
from app.schemas import BenchmarkTarget, JudgeTarget, MetricScores, RunReport

SAFE_SLUG_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def _slug(value: str) -> str:
    return SAFE_SLUG_RE.sub("_", value).strip("_")[:48] or "model"


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        )
        return out.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)


def run_benchmark_target(
    target: BenchmarkTarget,
    corpus_dir: Path,
    raw_qa_path: Path,
    results_dir: Path,
    limit: int | None = None,
    run_judge: bool = True,
    judge: JudgeTarget | None = None,
    client_factory: Callable[[str, str], OpenAI] | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> RunReport:
    """Evaluate one provider/model config over the dataset and persist sanitized RunReport."""
    pid, base_url, api_key = resolve_provider(target.provider, target.api_key, target.base_url)
    make_client = client_factory or (
        lambda k, u: OpenAI(api_key=k, base_url=u, timeout=30.0, max_retries=1)
    )
    cand_client = make_client(api_key, base_url)

    chunks = load_corpus_chunks(corpus_dir, chunk_size=300, chunk_overlap=40)
    retriever = build_retriever(target.rag_method, chunks)
    qa_samples = load_qa_samples(raw_qa_path)
    if limit is not None:
        if raw_qa_path.name == "raw_qa.jsonl" and limit < len(qa_samples):
            # Keep balanced answerable + unanswerable mix when slicing
            n_unans = max(1, round(limit * 0.3))
            n_ans = max(1, limit - n_unans)
            ans = [s for s in qa_samples if s.answerable][:n_ans]
            unans = [s for s in qa_samples if not s.answerable][:n_unans]
            qa_samples = ans + unans
        else:
            qa_samples = qa_samples[:limit]

    total = len(qa_samples)
    joined: list[dict[str, Any]] = []
    retrieval_latencies: list[float] = []
    generation_latencies: list[float] = []
    cand_prompt_tokens = 0
    cand_completion_tokens = 0
    consecutive_errors = 0
    fatal_error: str | None = None
    t_gen_total_start = time.perf_counter()

    for idx, sample in enumerate(qa_samples, start=1):
        t_ret = time.perf_counter()
        hits = retriever.retrieve(sample.question, top_k=target.top_k)
        ret_ms = round((time.perf_counter() - t_ret) * 1000.0, 2)
        retrieval_latencies.append(ret_ms)

        context = format_context(hits)
        retrieved_ids = [c.chunk_id for c, _ in hits]
        prompt = render_prompt(target.prompt_version, context=context, question=sample.question)

        answer = ""
        finish_reason: str | None = None
        gen_error: str | None = None
        p_toks = 0
        c_toks = 0

        t_gen = time.perf_counter()
        try:
            resp = cand_client.chat.completions.create(
                model=target.model,
                temperature=target.temperature,
                max_tokens=target.max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )
            choice = resp.choices[0]
            answer = (choice.message.content or "").strip()
            finish_reason = getattr(choice, "finish_reason", None)
            usage = getattr(resp, "usage", None)
            if usage:
                p_toks = int(getattr(usage, "prompt_tokens", 0) or 0)
                c_toks = int(getattr(usage, "completion_tokens", 0) or 0)
            consecutive_errors = 0
        except (OpenAIError, OSError, ValueError) as exc:
            gen_error = str(exc)
            consecutive_errors += 1
        gen_ms = round((time.perf_counter() - t_gen) * 1000.0, 2)
        generation_latencies.append(gen_ms)
        cand_prompt_tokens += p_toks
        cand_completion_tokens += c_toks

        citation = score_citation_sample(
            answer=answer,
            retrieved_doc_ids=retrieved_ids,
            gold_doc_ids=sample.gold_doc_ids,
            answerable=sample.answerable,
            chunk_text_map={c.chunk_id.lower(): c.text for c, _ in hits},
        )
        joined.append(
            {
                "id": sample.id,
                "question": sample.question,
                "answerable": sample.answerable,
                "reference_answer": sample.reference_answer,
                "context": context,
                "retrieved_chunks": [
                    {"chunk_id": c.chunk_id, "text": c.text, "score": str(s)} for c, s in hits
                ],
                "answer": answer,
                "finish_reason": finish_reason,
                "generation_error": gen_error,
                "status": classify_response_status(answer),
                "is_empty": is_empty_response(answer),
                "did_refuse": detect_refusal(answer),
                "retrieval_latency_ms": ret_ms,
                "latency_ms": gen_ms,
                "prompt_tokens": p_toks,
                "completion_tokens": c_toks,
                **citation,
            }
        )
        if on_progress:
            suffix = f" [ERROR: {gen_error[:120]}]" if gen_error else ""
            on_progress(idx, total, f"{pid}:{target.model} ({idx}/{total}){suffix}")

        # Fail fast on auth / missing-model / repeated errors instead of hanging for 10+ minutes
        if gen_error:
            err_lower = gen_error.lower()
            is_fatal = any(
                code in err_lower
                for code in ("401", "403", "404", "402", "invalid_api_key", "not found", "insufficient_quota")
            )
            if is_fatal or consecutive_errors >= 2:
                fatal_error = gen_error
                break

    if fatal_error and not any(not r["is_empty"] for r in joined):
        raise RuntimeError(f"{pid}:{target.model} failed: {fatal_error}")

    gen_total_ms = round((time.perf_counter() - t_gen_total_start) * 1000.0, 2)
    cit_agg = aggregate_citation_metrics(joined)
    ref_agg = aggregate_refusal_metrics(joined)

    # Judge scoring (supports separate neutral provider + key!)
    def _judge_prog(j_i: int, j_tot: int, j_msg: str) -> None:
        if on_progress:
            on_progress(total, total, f"{pid}:{target.model} — {j_msg}")

    t_judge = time.perf_counter()
    if run_judge:
        if judge is not None:
            j_pid, j_url, j_key = resolve_provider(judge.provider, judge.api_key, judge.base_url)
            j_model = judge.model or target.model
            j_client = make_client(j_key, j_url)
            judge_res = evaluate_factual_and_grounded(
                joined,
                use_judge=True,
                api_key=j_key,
                base_url=j_url,
                judge_model=j_model,
                backend_preference="openai_json_judge",
                client=j_client,
                on_progress=_judge_prog,
            )
            judge_backend_label = f"{j_pid}:{judge_res.backend}"
        else:
            judge_res = evaluate_factual_and_grounded(
                joined,
                use_judge=True,
                api_key=api_key,
                base_url=base_url,
                judge_model=target.model,
                backend_preference="openai_json_judge",
                client=cand_client,
                on_progress=_judge_prog,
            )
            judge_backend_label = f"{pid}:{judge_res.backend}"
    else:
        judge_res = evaluate_factual_and_grounded(joined, use_judge=False)
        judge_backend_label = judge_res.backend
    judge_ms = round((time.perf_counter() - t_judge) * 1000.0, 2)

    for item in joined:
        js = judge_res.per_sample.get(item["id"], {})
        item["factual_correctness"] = js.get("factual_correctness")
        item["groundedness"] = js.get("groundedness")

    n = len(joined)
    total_p = cand_prompt_tokens + judge_res.prompt_tokens
    total_c = cand_completion_tokens + judge_res.completion_tokens
    ans_non_empty = sum(1 for r in joined if r["answerable"] and not r["is_empty"])
    judge_error_rate = round(judge_res.judge_error_count / ans_non_empty, 4) if ans_non_empty else 0.0

    label_slug = _slug(target.label or f"{pid}_{target.model}_{target.prompt_version}")
    now = datetime.now(UTC)
    run_id = f"{now.strftime('%Y%m%d_%H%M%S')}_{label_slug}"

    report = RunReport(
        run_id=run_id,
        timestamp=now.isoformat(),
        config_name=target.label or f"{pid}/{target.model} ({target.prompt_version})",
        dataset_sha256=sha256_file(raw_qa_path),
        model=f"{pid}:{target.model}",
        task_name=f"byok_{target.prompt_version}_{target.rag_method}_k{target.top_k}",
        rag_method=target.rag_method,
        git_sha=_git_sha(),
        scores=MetricScores(
            factual_correctness_mean=judge_res.factual_correctness_mean,
            groundedness_mean=judge_res.groundedness_mean,
            citation_validity_rate=cit_agg["citation_validity_rate"],
            citation_precision=cit_agg["citation_precision"],
            citation_recall=cit_agg["citation_recall"],
            hallucinated_citation_rate=cit_agg["hallucinated_citation_rate"],
            refusal_recall=float(ref_agg["refusal_recall"]),
            false_refusal_rate=float(ref_agg["false_refusal_rate"]),
            empty_response_rate=float(ref_agg["empty_response_rate"]),
            empty_response_count=int(ref_agg["empty_response_count"]),
            exact_match=None,
            avg_retrieval_latency_ms=round(sum(retrieval_latencies) / n, 2) if n else 0.0,
            p95_retrieval_latency_ms=_percentile(retrieval_latencies, 95),
            avg_latency_ms=round(sum(generation_latencies) / n, 2) if n else None,
            p95_latency_ms=_percentile(generation_latencies, 95) if n else None,
            avg_total_tokens=round((total_p + total_c) / n, 1) if n else 0.0,
            total_prompt_tokens=total_p,
            total_completion_tokens=total_c,
            judge_prompt_tokens=judge_res.prompt_tokens,
            judge_completion_tokens=judge_res.completion_tokens,
            candidate_tokens_recorded=True,
            judge_error_count=judge_res.judge_error_count,
            judge_error_rate=judge_error_rate,
            judge_backend=judge_backend_label,
            num_samples=n,
        ),
        per_sample=joined,
        stage_latency_ms={
            "rag_total_ms": round(sum(retrieval_latencies), 2),
            "generation_total_ms": gen_total_ms,
            "judge_total_ms": judge_ms,
        },
    )

    out_dir = results_dir / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    # Guaranteed secret-free persistence
    (out_dir / "scores.json").write_text(
        json.dumps(report.model_dump(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report
