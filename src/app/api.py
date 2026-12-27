"""Hardened FastAPI service exposing evaluation runs, gate, live /infer, /metrics, and UIs."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse, RedirectResponse
from openai import OpenAI, OpenAIError
from pydantic import BaseModel, Field, ValidationError

from app.comparator import compare_reports
from app.evaluators.citation_eval import extract_citations
from app.evaluators.ragas_eval import score_groundedness_single
from app.evaluators.refusal_eval import classify_response_status
from app.metrics import (
    record_gate_result,
    record_infer_metrics,
    record_run_metrics,
    render_prometheus,
)
from app.prompts import render_prompt
from app.rag_prep import build_retriever, format_context, load_corpus_chunks
from app.schemas import GateResult, InferRequest, InferResponse, RunReport
from app.scorer import _find_latest, score_run

load_dotenv()
logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT_DIR / "results"
BASELINES_DIR = ROOT_DIR / "baselines"
CORPUS_DIR = ROOT_DIR / "corpus"
THRESHOLDS_PATH = ROOT_DIR / "configs" / "thresholds.yaml"
JOBS_DB_PATH = ROOT_DIR / ".cache" / "jobs.db"
STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_DASHBOARD = STATIC_DIR / "dashboard.html"
STATIC_PLAYGROUND = STATIC_DIR / "playground.html"

_JOB_LOCK = threading.Lock()
_EVAL_SEMAPHORE = threading.Semaphore(1)

app = FastAPI(
    title="LLM Evaluation & Regression Framework",
    version="0.2.0",
    description="Local API wrapping EleutherAI/lm-evaluation-harness, live RAG /infer, and Prometheus metrics.",
)


class EvaluateRequest(BaseModel):
    job_config: str = "configs/job_pr_smoke.yaml"
    dataset_path: str = "datasets/api_docs_v1/dev_smoke.jsonl"
    config_name: str = Field(default="api_run", pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    use_judge: bool = True


def _safe_resolve(rel_path: str) -> Path:
    """Resolve a user-supplied relative path strictly inside ROOT_DIR (blocks traversal)."""
    candidate = (ROOT_DIR / rel_path).resolve()
    try:
        candidate.relative_to(ROOT_DIR.resolve())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid path outside workspace: {rel_path}") from exc
    return candidate


def _init_jobs_db() -> None:
    JOBS_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(JOBS_DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                config_name TEXT NOT NULL,
                run_id TEXT,
                error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def _upsert_job(
    job_id: str,
    status: str,
    config_name: str,
    run_id: str | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    now = datetime.now(UTC).isoformat()
    with _JOB_LOCK:
        _init_jobs_db()
        with sqlite3.connect(JOBS_DB_PATH) as conn:
            conn.execute(
                """
                INSERT INTO jobs (job_id, status, config_name, run_id, error, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    status=excluded.status,
                    run_id=COALESCE(excluded.run_id, jobs.run_id),
                    error=excluded.error,
                    updated_at=excluded.updated_at
                """,
                (job_id, status, config_name, run_id, error, now, now),
            )
            conn.commit()
    return {
        "job_id": job_id,
        "status": status,
        "config_name": config_name,
        "run_id": run_id,
        "error": error,
        "updated_at": now,
    }


def _get_job(job_id: str) -> dict[str, Any] | None:
    if not JOBS_DB_PATH.exists():
        return None
    with sqlite3.connect(JOBS_DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
    return dict(row) if row else None


def _list_jobs(limit: int = 20) -> list[dict[str, Any]]:
    if not JOBS_DB_PATH.exists():
        return []
    with sqlite3.connect(JOBS_DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def _load_all_runs() -> list[RunReport]:
    runs: list[RunReport] = []
    if not RESULTS_DIR.exists():
        return runs
    for score_file in sorted(RESULTS_DIR.rglob("scores.json")):
        try:
            report = RunReport.model_validate(json.loads(score_file.read_text(encoding="utf-8")))
            record_run_metrics(report)
            runs.append(report)
        except (OSError, ValueError, ValidationError) as exc:
            logger.warning("Skipping unreadable score file %s: %s", score_file, exc)
            continue
    runs.sort(key=lambda r: r.timestamp, reverse=True)
    return runs


def _execute_lm_eval_job(job_id: str, req: EvaluateRequest) -> None:
    if not _EVAL_SEMAPHORE.acquire(blocking=False):
        _upsert_job(job_id, "failed", req.config_name, error="Another evaluation job is already running")
        return
    _upsert_job(job_id, "running", req.config_name)
    out_dir = RESULTS_DIR / req.config_name
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_cfg_path: Path | None = None
    try:
        job_path = _safe_resolve(req.job_config)
        dataset_path = _safe_resolve(req.dataset_path)
        job_cfg = yaml.safe_load(job_path.read_text(encoding="utf-8")) or {}
        # Guarantee lm-eval writes directly into out_dir regardless of template output_path
        job_cfg["output_path"] = str(out_dir)

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False, encoding="utf-8"
        ) as tmp:
            yaml.safe_dump(job_cfg, tmp, sort_keys=False)
            tmp_cfg_path = Path(tmp.name)

        subprocess.run(
            [sys.executable, "-m", "lm_eval", "run", "--config", str(tmp_cfg_path)],
            cwd=str(ROOT_DIR),
            check=True,
            timeout=900,
        )
        samples = _find_latest(out_dir, "samples_*.jsonl")
        if samples is None:
            raise FileNotFoundError(f"No samples_*.jsonl found in {out_dir}")
        model_name = str((job_cfg.get("model_args") or {}).get("model", "unknown"))
        task_name = str((job_cfg.get("tasks") or ["api_docs_v1"])[0])
        report = score_run(
            dataset_path=dataset_path,
            samples_path=samples,
            out_dir=out_dir,
            config_name=req.config_name,
            model_name=model_name,
            task_name=task_name,
            use_judge=req.use_judge,
            lm_eval_results_path=_find_latest(out_dir, "results_*.json"),
        )
        record_run_metrics(report)
        _upsert_job(job_id, "completed", req.config_name, run_id=report.run_id)
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError, HTTPException) as exc:
        _upsert_job(job_id, "failed", req.config_name, error=str(exc))
    finally:
        if tmp_cfg_path and tmp_cfg_path.exists():
            tmp_cfg_path.unlink(missing_ok=True)
        _EVAL_SEMAPHORE.release()


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/dashboard")


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": app.version,
        "results_dir": str(RESULTS_DIR),
        "runs_count": len(_load_all_runs()),
        "inferway_configured": bool(os.getenv("INFERWAY_API_KEY") or os.getenv("OPENAI_API_KEY")),
    }


@app.post("/evaluate", status_code=202)
def trigger_evaluation(req: EvaluateRequest, background_tasks: BackgroundTasks) -> dict[str, Any]:
    job_path = _safe_resolve(req.job_config)
    dataset_path = _safe_resolve(req.dataset_path)
    if not job_path.exists():
        raise HTTPException(status_code=404, detail=f"Job config not found: {req.job_config}")
    if not dataset_path.exists():
        raise HTTPException(status_code=404, detail=f"Dataset not found: {req.dataset_path}")
    job_id = f"job-{uuid.uuid4().hex[:8]}"
    record = _upsert_job(job_id, "queued", req.config_name)
    background_tasks.add_task(_execute_lm_eval_job, job_id, req)
    return record


@app.get("/jobs")
def list_jobs() -> list[dict[str, Any]]:
    return _list_jobs()


@app.get("/jobs/{job_id}")
def get_job_status(job_id: str) -> dict[str, Any]:
    job = _get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return job


@app.get("/runs", response_model=list[RunReport])
def list_runs() -> list[RunReport]:
    return _load_all_runs()


@app.get("/runs/{run_id}", response_model=RunReport)
def get_run(run_id: str) -> RunReport:
    for report in _load_all_runs():
        if report.run_id == run_id or report.config_name == run_id:
            return report
    raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")


def _resolve_comparison(
    candidate: str, baseline: str | None, fail_on_missing: bool
) -> tuple[GateResult, str]:
    runs = _load_all_runs()
    by_id = {r.run_id: r for r in runs}
    by_name = {r.config_name: r for r in runs}

    cand_report = by_id.get(candidate) or by_name.get(candidate)
    if cand_report is None:
        raise HTTPException(status_code=404, detail=f"Candidate run not found: {candidate}")

    base_report: RunReport | None = None
    if baseline:
        base_report = by_id.get(baseline) or by_name.get(baseline)
        if base_report is None:
            raise HTTPException(status_code=404, detail=f"Baseline run not found: {baseline}")
    else:
        default_base = BASELINES_DIR / "main.json"
        if default_base.exists():
            base_report = RunReport.model_validate(json.loads(default_base.read_text(encoding="utf-8")))

    thresholds = yaml.safe_load(THRESHOLDS_PATH.read_text(encoding="utf-8")) or {}
    return (
        compare_reports(base_report, cand_report, thresholds, fail_on_missing=fail_on_missing),
        cand_report.config_name,
    )


@app.get("/compare", response_model=GateResult)
def compare_runs(
    candidate: str, baseline: str | None = None, fail_on_missing: bool = True
) -> GateResult:
    """Read-only comparison (never inflates Prometheus gate failure counters)."""
    result, _ = _resolve_comparison(candidate, baseline, fail_on_missing=fail_on_missing)
    return result


@app.post("/compare/gate", response_model=GateResult)
def run_compare_gate(
    candidate: str, baseline: str | None = None, fail_on_missing: bool = True
) -> GateResult:
    """Explicit gate evaluation that records failures once per (candidate, baseline) pair."""
    result, config_name = _resolve_comparison(candidate, baseline, fail_on_missing=fail_on_missing)
    record_gate_result(result, config_name)
    return result


def _create_openai_client(api_key: str, base_url: str) -> OpenAI:
    return OpenAI(base_url=base_url, api_key=api_key, timeout=60.0)


@app.post("/infer", response_model=InferResponse)
def live_infer(req: InferRequest) -> InferResponse:
    """Interactive RAG + Inferway endpoint measuring REAL retrieval and HTTP generation latency."""
    api_key = os.getenv("INFERWAY_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("INFERWAY_BASE_URL", "https://api.inferway.ai/v1")
    model = req.model or os.getenv("INFERWAY_MODEL") or "qwen/qwen4-35b-a3b-uncensored"
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="INFERWAY_API_KEY (or OPENAI_API_KEY) is not configured in .env or environment.",
        )

    chunks = load_corpus_chunks(CORPUS_DIR, chunk_size=300, chunk_overlap=40)
    retriever = build_retriever(req.rag_method, chunks)
    t_ret = time.perf_counter()
    hits = retriever.retrieve(req.question, top_k=req.top_k)
    retrieval_ms = round((time.perf_counter() - t_ret) * 1000.0, 2)

    context = format_context(hits)
    retrieved_ids = [c.chunk_id for c, _ in hits]
    prompt = render_prompt(req.prompt_version, context=context, question=req.question)

    client = _create_openai_client(api_key=api_key, base_url=base_url)
    t_gen = time.perf_counter()
    try:
        resp = client.chat.completions.create(
            model=model,
            temperature=req.temperature,
            max_tokens=req.max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
    except (OpenAIError, OSError) as exc:
        raise HTTPException(status_code=502, detail=f"Inferway API error: {exc}") from exc
    generation_ms = round((time.perf_counter() - t_gen) * 1000.0, 2)

    choice = resp.choices[0]
    answer = (choice.message.content or "").strip()
    finish_reason = getattr(choice, "finish_reason", None)
    usage = getattr(resp, "usage", None)
    p_toks = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
    c_toks = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0

    cited = extract_citations(answer)
    retrieved_lower = {cid.lower() for cid in retrieved_ids}
    valid_ids = [cid for cid in cited if cid in retrieved_lower]
    hallucinated_ids = [cid for cid in cited if cid not in retrieved_lower]
    status = classify_response_status(answer)

    groundedness: float | None = None
    judge_backend = "disabled"
    judge_error: str | None = None
    if req.run_judge:
        groundedness, judge_backend, judge_error, j_pt, j_ct = score_groundedness_single(
            question=req.question,
            context=context,
            answer=answer,
            api_key=api_key,
            base_url=base_url,
            judge_model=os.getenv("INFERWAY_JUDGE_MODEL") or model,
        )
        p_toks += j_pt
        c_toks += j_ct

    record_infer_metrics(
        status=status,
        prompt_version=req.prompt_version,
        rag_method=req.rag_method,
        model=model,
        retrieval_ms=retrieval_ms,
        generation_ms=generation_ms,
        prompt_tokens=p_toks,
        completion_tokens=c_toks,
    )

    return InferResponse(
        question=req.question,
        answer=answer,
        status=status,
        finish_reason=finish_reason,
        model=model,
        prompt_version=req.prompt_version,
        rag_method=req.rag_method,
        top_k=req.top_k,
        cited_ids=cited,
        valid_ids=valid_ids,
        hallucinated_ids=hallucinated_ids,
        retrieved_chunks=[
            {"chunk_id": c.chunk_id, "score": s, "text": c.text} for c, s in hits
        ],
        retrieval_latency_ms=retrieval_ms,
        generation_latency_ms=generation_ms,
        prompt_tokens=p_toks,
        completion_tokens=c_toks,
        groundedness=groundedness,
        judge_backend=judge_backend,
        judge_error=judge_error,
    )


@app.get("/metrics")
def prometheus_metrics() -> Response:
    _load_all_runs()
    payload, content_type = render_prometheus()
    return Response(content=payload, media_type=content_type)


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard() -> HTMLResponse:
    if not STATIC_DASHBOARD.exists():
        raise HTTPException(status_code=404, detail="Dashboard HTML not found")
    return HTMLResponse(content=STATIC_DASHBOARD.read_text(encoding="utf-8"))


@app.get("/playground", response_class=HTMLResponse)
def playground() -> HTMLResponse:
    if not STATIC_PLAYGROUND.exists():
        raise HTTPException(status_code=404, detail="Playground HTML not found")
    return HTMLResponse(content=STATIC_PLAYGROUND.read_text(encoding="utf-8"))
