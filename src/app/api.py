"""Hardened FastAPI platform exposing BYOK multi-provider benchmarking, live /infer, /metrics, and UIs."""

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

from app.benchmark_runner import run_benchmark_target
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
from app.providers import list_providers_public, resolve_provider
from app.rag_prep import build_retriever, format_context, load_corpus_chunks
from app.schemas import (
    BenchmarkRequest,
    GateResult,
    InferRequest,
    InferResponse,
    ProviderModelsRequest,
    RunReport,
)
from app.scorer import _find_latest, score_run

load_dotenv()
logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT_DIR / "results"
BASELINES_DIR = ROOT_DIR / "baselines"
CORPUS_DIR = ROOT_DIR / "corpus"
DATASETS_DIR = ROOT_DIR / "datasets" / "api_docs_v1"
THRESHOLDS_PATH = ROOT_DIR / "configs" / "thresholds.yaml"
JOBS_DB_PATH = ROOT_DIR / ".cache" / "jobs.db"
STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_PLATFORM = STATIC_DIR / "platform.html"
STATIC_DASHBOARD = STATIC_DIR / "dashboard.html"
STATIC_PLAYGROUND = STATIC_DIR / "playground.html"

_JOB_LOCK = threading.Lock()
_EVAL_SEMAPHORE = threading.Semaphore(1)

app = FastAPI(
    title="LLM Evaluation & BYOK Benchmark Platform",
    version="0.3.0",
    description="Multi-provider BYOK evaluation platform (Inferway, Gemini, Groq, OpenAI, OpenRouter, Ollama).",
)


class EvaluateRequest(BaseModel):
    job_config: str = "configs/job_pr_smoke.yaml"
    dataset_path: str = "datasets/api_docs_v1/dev_smoke.jsonl"
    config_name: str = Field(default="api_run", pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    use_judge: bool = True


def _safe_resolve(rel_path: str) -> Path:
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
                run_ids_json TEXT,
                progress_done INTEGER DEFAULT 0,
                progress_total INTEGER DEFAULT 0,
                progress_message TEXT,
                error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        # Migrate older jobs table created in v0.2.0
        existing_cols = {
            row[1] for row in conn.execute("PRAGMA table_info(jobs)").fetchall()
        }
        migrations = {
            "run_ids_json": "TEXT",
            "progress_done": "INTEGER DEFAULT 0",
            "progress_total": "INTEGER DEFAULT 0",
            "progress_message": "TEXT",
        }
        for col, col_type in migrations.items():
            if col not in existing_cols:
                conn.execute(f"ALTER TABLE jobs ADD COLUMN {col} {col_type}")
        conn.commit()


def _upsert_job(
    job_id: str,
    status: str,
    config_name: str,
    run_id: str | None = None,
    run_ids: list[str] | None = None,
    progress_done: int = 0,
    progress_total: int = 0,
    progress_message: str | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    now = datetime.now(UTC).isoformat()
    run_ids_json = json.dumps(run_ids) if run_ids is not None else None
    with _JOB_LOCK:
        _init_jobs_db()
        with sqlite3.connect(JOBS_DB_PATH) as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, status, config_name, run_id, run_ids_json,
                    progress_done, progress_total, progress_message, error, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    status=excluded.status,
                    run_id=COALESCE(excluded.run_id, jobs.run_id),
                    run_ids_json=COALESCE(excluded.run_ids_json, jobs.run_ids_json),
                    progress_done=excluded.progress_done,
                    progress_total=excluded.progress_total,
                    progress_message=COALESCE(excluded.progress_message, jobs.progress_message),
                    error=excluded.error,
                    updated_at=excluded.updated_at
                """,
                (
                    job_id,
                    status,
                    config_name,
                    run_id,
                    run_ids_json,
                    progress_done,
                    progress_total,
                    progress_message,
                    error,
                    now,
                    now,
                ),
            )
            conn.commit()
    return {
        "job_id": job_id,
        "status": status,
        "config_name": config_name,
        "run_id": run_id,
        "run_ids": run_ids or [],
        "progress_done": progress_done,
        "progress_total": progress_total,
        "progress_message": progress_message,
        "error": error,
        "updated_at": now,
    }


def _row_to_job(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    raw_ids = data.pop("run_ids_json", None)
    data["run_ids"] = json.loads(raw_ids) if raw_ids else ([data["run_id"]] if data.get("run_id") else [])
    return data


def _get_job(job_id: str) -> dict[str, Any] | None:
    if not JOBS_DB_PATH.exists():
        return None
    _init_jobs_db()
    with sqlite3.connect(JOBS_DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
    return _row_to_job(row) if row else None


def _list_jobs(limit: int = 20) -> list[dict[str, Any]]:
    if not JOBS_DB_PATH.exists():
        return []
    _init_jobs_db()
    with sqlite3.connect(JOBS_DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [_row_to_job(r) for r in rows]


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


def _create_openai_client(api_key: str, base_url: str) -> OpenAI:
    return OpenAI(base_url=base_url, api_key=api_key, timeout=30.0, max_retries=1)


def _execute_lm_eval_job(job_id: str, req: EvaluateRequest) -> None:
    if not _EVAL_SEMAPHORE.acquire(blocking=False):
        _upsert_job(job_id, "failed", req.config_name, error="Another evaluation job is already running")
        return
    _upsert_job(job_id, "running", req.config_name, progress_message="Running lm-eval harness...")
    out_dir = RESULTS_DIR / req.config_name
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_cfg_path: Path | None = None
    try:
        job_path = _safe_resolve(req.job_config)
        dataset_path = _safe_resolve(req.dataset_path)
        job_cfg = yaml.safe_load(job_path.read_text(encoding="utf-8")) or {}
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
        _upsert_job(
            job_id, "completed", req.config_name, run_id=report.run_id, run_ids=[report.run_id]
        )
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError, HTTPException) as exc:
        _upsert_job(job_id, "failed", req.config_name, error=str(exc))
    finally:
        if tmp_cfg_path and tmp_cfg_path.exists():
            tmp_cfg_path.unlink(missing_ok=True)
        _EVAL_SEMAPHORE.release()


def _execute_benchmark_job(job_id: str, req: BenchmarkRequest) -> None:
    if not _EVAL_SEMAPHORE.acquire(blocking=False):
        _upsert_job(
            job_id, "failed", "benchmark", error="Another evaluation/benchmark job is already running"
        )
        return
    raw_qa_path = DATASETS_DIR / ("dev_smoke.jsonl" if req.dataset == "dev_smoke" else "raw_qa.jsonl")
    total_samples = req.limit or (10 if req.dataset == "dev_smoke" else 30)
    grand_total = len(req.targets) * total_samples
    completed_runs: list[str] = []
    target_errors: list[str] = []
    done_so_far = 0
    _upsert_job(
        job_id,
        "running",
        f"benchmark_{len(req.targets)}_models",
        progress_done=0,
        progress_total=grand_total,
        progress_message="Starting benchmark...",
    )
    try:
        for t_idx, target in enumerate(req.targets):
            base_offset = t_idx * total_samples

            def _progress(i: int, tot: int, msg: str, offset: int = base_offset) -> None:
                _upsert_job(
                    job_id,
                    "running",
                    f"benchmark_{len(req.targets)}_models",
                    run_ids=completed_runs,
                    progress_done=min(grand_total, offset + i),
                    progress_total=grand_total,
                    progress_message=msg,
                )

            try:
                report = run_benchmark_target(
                    target=target,
                    corpus_dir=CORPUS_DIR,
                    raw_qa_path=raw_qa_path,
                    results_dir=RESULTS_DIR,
                    limit=req.limit,
                    run_judge=req.run_judge,
                    judge=req.judge,
                    client_factory=_create_openai_client,
                    on_progress=_progress,
                )
                record_run_metrics(report)
                completed_runs.append(report.run_id)
                done_so_far = (t_idx + 1) * total_samples
                _upsert_job(
                    job_id,
                    "running",
                    f"benchmark_{len(req.targets)}_models",
                    run_id=completed_runs[-1],
                    run_ids=completed_runs,
                    progress_done=min(grand_total, done_so_far),
                    progress_total=grand_total,
                    progress_message=f"Finished {report.config_name}",
                )
            except (OSError, ValueError, RuntimeError, OpenAIError) as t_exc:
                msg = f"{target.provider}:{target.model} — {t_exc}"
                logger.warning("Benchmark target failed: %s", msg)
                target_errors.append(msg)
                done_so_far = (t_idx + 1) * total_samples
                _upsert_job(
                    job_id,
                    "running",
                    f"benchmark_{len(req.targets)}_models",
                    run_ids=completed_runs,
                    progress_done=min(grand_total, done_so_far),
                    progress_total=grand_total,
                    progress_message=f"Skipped {target.provider}:{target.model} (error)",
                    error=" | ".join(target_errors),
                )

        final_status = "completed" if completed_runs else "failed"
        _upsert_job(
            job_id,
            final_status,
            f"benchmark_{len(req.targets)}_models",
            run_id=completed_runs[-1] if completed_runs else None,
            run_ids=completed_runs,
            progress_done=grand_total,
            progress_total=grand_total,
            progress_message=(
                f"Completed {len(completed_runs)}/{len(req.targets)} model(s)"
                + (f" ({len(target_errors)} failed)" if target_errors else "")
            ),
            error=" | ".join(target_errors) if target_errors else None,
        )
    finally:
        _EVAL_SEMAPHORE.release()


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/platform")


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": app.version,
        "results_dir": str(RESULTS_DIR),
        "runs_count": len(_load_all_runs()),
        "inferway_configured": bool(os.getenv("INFERWAY_API_KEY") or os.getenv("OPENAI_API_KEY")),
    }


@app.get("/providers")
def get_providers() -> list[dict[str, Any]]:
    return list_providers_public()


@app.post("/providers/models")
def fetch_provider_models(req: ProviderModelsRequest) -> dict[str, Any]:
    """Verify a BYOK key live and return available model IDs + latency (key never stored)."""
    try:
        pid, base_url, api_key = resolve_provider(req.provider, req.api_key, req.base_url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    client = _create_openai_client(api_key=api_key, base_url=base_url)
    t0 = time.perf_counter()
    try:
        listing = client.models.list()
        model_ids = sorted({m.id for m in getattr(listing, "data", []) if getattr(m, "id", None)})
    except (OpenAIError, OSError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=f"Failed to list models for {pid}: {exc}") from exc
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "provider": pid,
        "base_url": base_url,
        "models": model_ids[:120],
        "count": len(model_ids),
        "latency_ms": latency_ms,
    }


@app.post("/benchmark", status_code=202)
def start_benchmark(req: BenchmarkRequest, background_tasks: BackgroundTasks) -> dict[str, Any]:
    """Validate BYOK targets upfront (without storing keys!) and start background benchmark."""
    for idx, target in enumerate(req.targets, start=1):
        try:
            resolve_provider(target.provider, target.api_key, target.base_url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Target #{idx}: {exc}") from exc
    if req.run_judge and req.judge is not None:
        try:
            resolve_provider(req.judge.provider, req.judge.api_key, req.judge.base_url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Judge: {exc}") from exc

    job_id = f"bench-{uuid.uuid4().hex[:8]}"
    total_samples = req.limit or (10 if req.dataset == "dev_smoke" else 30)
    record = _upsert_job(
        job_id,
        "queued",
        f"benchmark_{len(req.targets)}_models",
        progress_done=0,
        progress_total=len(req.targets) * total_samples,
        progress_message="Queued",
    )
    background_tasks.add_task(_execute_benchmark_job, job_id, req)
    return record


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
    result, _ = _resolve_comparison(candidate, baseline, fail_on_missing=fail_on_missing)
    return result


@app.post("/compare/gate", response_model=GateResult)
def run_compare_gate(
    candidate: str, baseline: str | None = None, fail_on_missing: bool = True
) -> GateResult:
    result, config_name = _resolve_comparison(candidate, baseline, fail_on_missing=fail_on_missing)
    record_gate_result(result, config_name)
    return result


@app.post("/infer", response_model=InferResponse)
def live_infer(req: InferRequest) -> InferResponse:
    """Interactive BYOK RAG endpoint measuring REAL retrieval and HTTP generation latency."""
    try:
        pid, base_url, api_key = resolve_provider(req.provider, req.api_key, req.base_url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    model = req.model or (
        os.getenv("INFERWAY_MODEL") if pid == "inferway" else None
    ) or "qwen/qwen4-35b-a3b-uncensored"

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
        raise HTTPException(status_code=502, detail=f"{pid} API error: {exc}") from exc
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
        if req.judge is not None:
            j_pid, j_url, j_key = resolve_provider(
                req.judge.provider, req.judge.api_key, req.judge.base_url
            )
            j_model = req.judge.model or model
        else:
            j_pid, j_url, j_key = pid, base_url, api_key
            j_model = model
        groundedness, j_be, judge_error, j_pt, j_ct = score_groundedness_single(
            question=req.question,
            context=context,
            answer=answer,
            api_key=j_key,
            base_url=j_url,
            judge_model=j_model,
        )
        judge_backend = f"{j_pid}:{j_be}"
        p_toks += j_pt
        c_toks += j_ct

    record_infer_metrics(
        status=status,
        prompt_version=req.prompt_version,
        rag_method=req.rag_method,
        model=f"{pid}:{model}",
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
        provider=pid,
        model=model,
        prompt_version=req.prompt_version,
        rag_method=req.rag_method,
        top_k=req.top_k,
        cited_ids=cited,
        valid_ids=valid_ids,
        hallucinated_ids=hallucinated_ids,
        retrieved_chunks=[{"chunk_id": c.chunk_id, "score": s, "text": c.text} for c, s in hits],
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


@app.get("/platform", response_class=HTMLResponse)
def platform() -> HTMLResponse:
    if not STATIC_PLATFORM.exists():
        raise HTTPException(status_code=404, detail="Platform HTML not found")
    return HTMLResponse(content=STATIC_PLATFORM.read_text(encoding="utf-8"))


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
