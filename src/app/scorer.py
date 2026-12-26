"""Post-run scorer merging lm-evaluation-harness outputs with the 4 trust checks.

Reads `samples_*.jsonl` produced by `lm-eval --log_samples` (or any JSONL with
`id` + `answer`), joins with the enriched RAG dataset, runs citation accuracy,
2x2 refusal matrix, and optional Ragas/Inferway judge scoring, and writes
`scores.json` + `summary.md`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from app.evaluators.citation_eval import aggregate_citation_metrics, score_citation_sample
from app.evaluators.ragas_eval import evaluate_factual_and_grounded
from app.evaluators.refusal_eval import aggregate_refusal_metrics, detect_refusal
from app.rag_prep import sha256_file
from app.schemas import MetricScores, RunReport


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


def _find_latest(directory: Path, pattern: str) -> Path | None:
    matches = sorted(directory.rglob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0] if matches else None


def _extract_lm_eval_response(row: dict[str, Any]) -> str:
    """Support both lm-eval `samples_*.jsonl` and simple `{"id", "answer"}` files."""
    if "answer" in row and isinstance(row["answer"], str):
        return row["answer"]
    filtered = row.get("filtered_resps")
    if isinstance(filtered, list) and filtered:
        return str(filtered[0])
    if isinstance(filtered, str):
        return filtered
    resps = row.get("resps")
    if isinstance(resps, list) and resps:
        first = resps[0]
        if isinstance(first, list) and first:
            return str(first[0])
        return str(first)
    return ""


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def score_run(
    dataset_path: Path,
    samples_path: Path,
    out_dir: Path,
    config_name: str = "manual",
    model_name: str = "unknown",
    task_name: str = "api_docs_v1",
    use_judge: bool = True,
    lm_eval_results_path: Path | None = None,
) -> RunReport:
    t_start = time.perf_counter()
    enriched_rows = _load_jsonl(dataset_path)
    by_id = {r["id"]: r for r in enriched_rows}
    by_question = {r["question"].strip(): r for r in enriched_rows}

    raw_samples = _load_jsonl(samples_path)
    joined: list[dict[str, Any]] = []
    latencies: list[float] = []
    prompt_tokens = 0
    completion_tokens = 0

    for row in raw_samples:
        doc = row.get("doc") if isinstance(row.get("doc"), dict) else row
        rec = by_id.get(doc.get("id")) or by_question.get((doc.get("question") or "").strip())
        if rec is None:
            continue
        answer = _extract_lm_eval_response(row)
        latency = float(row.get("latency_ms", rec.get("retrieval_latency_ms", 0.0)))
        latencies.append(latency)
        prompt_tokens += int(row.get("prompt_tokens", 0) or 0)
        completion_tokens += int(row.get("completion_tokens", 0) or 0)

        citation = score_citation_sample(
            answer=answer,
            retrieved_doc_ids=rec.get("retrieved_doc_ids", []),
            gold_doc_ids=rec.get("gold_doc_ids", []),
            answerable=rec["answerable"],
        )
        did_refuse = detect_refusal(answer)
        joined.append(
            {
                "id": rec["id"],
                "question": rec["question"],
                "answerable": rec["answerable"],
                "reference_answer": rec.get("reference_answer", ""),
                "context": rec.get("context", ""),
                "retrieved_chunks": rec.get("retrieved_chunks", []),
                "answer": answer,
                "did_refuse": did_refuse,
                "latency_ms": round(latency, 2),
                **citation,
            }
        )

    cit_agg = aggregate_citation_metrics(joined)
    ref_agg = aggregate_refusal_metrics(joined)

    t_judge = time.perf_counter()
    judge_res = evaluate_factual_and_grounded(joined, use_judge=use_judge)
    judge_ms = round((time.perf_counter() - t_judge) * 1000.0, 2)

    for item in joined:
        j_scores = judge_res.per_sample.get(item["id"], {})
        item["factual_correctness"] = j_scores.get("factual_correctness")
        item["groundedness"] = j_scores.get("groundedness")

    exact_match: float | None = None
    if lm_eval_results_path and lm_eval_results_path.exists():
        lm_json = json.loads(lm_eval_results_path.read_text(encoding="utf-8"))
        task_metrics = (lm_json.get("results") or {}).get(task_name) or next(
            iter((lm_json.get("results") or {}).values()), {}
        )
        for key, val in task_metrics.items():
            if "exact_match" in key and isinstance(val, (int, float)):
                exact_match = round(float(val), 4)
                break
        if model_name == "unknown":
            model_name = str(lm_json.get("model_name") or model_name)

    total_p_toks = prompt_tokens + judge_res.prompt_tokens
    total_c_toks = completion_tokens + judge_res.completion_tokens
    n = len(joined)
    avg_tokens = round((total_p_toks + total_c_toks) / n, 1) if n else 0.0
    total_rag_ms = round(sum(r.get("retrieval_latency_ms", 0.0) for r in enriched_rows), 2)

    now = datetime.now(UTC)
    run_id = f"{now.strftime('%Y%m%d_%H%M%S')}_{config_name}"
    report = RunReport(
        run_id=run_id,
        timestamp=now.isoformat(),
        config_name=config_name,
        dataset_sha256=sha256_file(dataset_path),
        model=model_name,
        task_name=task_name,
        rag_method=enriched_rows[0].get("retrieval_method", "bm25") if enriched_rows else "bm25",
        git_sha=_git_sha(),
        scores=MetricScores(
            factual_correctness_mean=judge_res.factual_correctness_mean,
            groundedness_mean=judge_res.groundedness_mean,
            citation_validity_rate=cit_agg["citation_validity_rate"],
            citation_precision=cit_agg["citation_precision"],
            citation_recall=cit_agg["citation_recall"],
            hallucinated_citation_rate=cit_agg["hallucinated_citation_rate"],
            refusal_recall=ref_agg["refusal_recall"],
            false_refusal_rate=ref_agg["false_refusal_rate"],
            exact_match=exact_match,
            avg_latency_ms=round(sum(latencies) / n, 2) if n else 0.0,
            p95_latency_ms=_percentile(latencies, 95),
            avg_total_tokens=avg_tokens,
            total_prompt_tokens=total_p_toks,
            total_completion_tokens=total_c_toks,
            judge_error_count=judge_res.judge_error_count,
            num_samples=n,
        ),
        per_sample=joined,
        stage_latency_ms={
            "rag_total_ms": total_rag_ms,
            "judge_total_ms": judge_ms,
            "scoring_total_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
        },
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scores.json").write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    (out_dir / "summary.md").write_text(render_summary_md(report, judge_res.backend), encoding="utf-8")
    return report


def render_summary_md(report: RunReport, judge_backend: str = "disabled") -> str:
    s = report.scores
    fmt = lambda v: "n/a" if v is None else f"{v:.4f}"
    lines = [
        f"# Evaluation Summary — `{report.run_id}`",
        "",
        f"- **Model**: `{report.model}`  |  **Task**: `{report.task_name}`  |  **RAG**: `{report.rag_method}`",
        f"- **Samples**: `{s.num_samples}`  |  **Dataset SHA-256**: `{report.dataset_sha256[:12]}...`  |  **Judge**: `{judge_backend}` (errors: `{s.judge_error_count}`)",
        "",
        "| Metric | Score |",
        "|---|---:|",
        f"| Factual correctness | {fmt(s.factual_correctness_mean)} |",
        f"| Groundedness (Faithfulness) | {fmt(s.groundedness_mean)} |",
        f"| Citation validity rate | {s.citation_validity_rate:.4f} |",
        f"| Citation precision | {s.citation_precision:.4f} |",
        f"| Citation recall | {s.citation_recall:.4f} |",
        f"| Hallucinated citation rate | {s.hallucinated_citation_rate:.4f} |",
        f"| Refusal recall (unanswerable) | {s.refusal_recall:.4f} |",
        f"| False refusal rate (answerable) | {s.false_refusal_rate:.4f} |",
        f"| Exact match (lm-eval) | {fmt(s.exact_match)} |",
        f"| Avg / p95 latency (ms) | {s.avg_latency_ms:.1f} / {s.p95_latency_ms:.1f} |",
        f"| Avg total tokens | {s.avg_total_tokens:.1f} |",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Score lm-eval samples_*.jsonl with the 4 checks.")
    parser.add_argument(
        "--dataset", type=Path, default=Path("datasets/api_docs_v1/enriched_bm25_k3.jsonl")
    )
    parser.add_argument("--run-dir", type=Path, required=True, help="lm-eval --output_path folder")
    parser.add_argument("--samples", type=Path, default=None, help="Explicit samples_*.jsonl path")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--config-name", default="run")
    parser.add_argument("--model", default=None)
    parser.add_argument("--task", default="api_docs_v1_prompt_v1")
    parser.add_argument("--no-judge", action="store_true", help="Skip LLM judge (offline scoring)")
    args = parser.parse_args()

    samples_path = args.samples or _find_latest(args.run_dir, "samples_*.jsonl")
    if samples_path is None or not samples_path.exists():
        raise FileNotFoundError(f"Could not find samples_*.jsonl under {args.run_dir}")

    lm_results = _find_latest(args.run_dir, "results_*.json")
    out_dir = args.out_dir or args.run_dir
    model_name = args.model or os.getenv("INFERWAY_MODEL") or "unknown"
    score_run(
        dataset_path=args.dataset,
        samples_path=samples_path,
        out_dir=out_dir,
        config_name=args.config_name,
        model_name=model_name,
        task_name=args.task,
        use_judge=not args.no_judge,
        lm_eval_results_path=lm_results,
    )
    print((out_dir / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
