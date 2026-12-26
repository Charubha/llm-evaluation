"""FastAPI service exposing evaluation runs, comparison gate, /metrics, and /dashboard."""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from typing import Any

import yaml
from fastapi import BackgroundTasks, FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

from app.comparator import compare_reports
from app.metrics import EVAL_GATE_FAILURES_TOTAL, record_run_metrics, render_prometheus
from app.schemas import GateResult, RunReport
from app.scorer import _find_latest, score_run

ROOT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT_DIR / "results"
BASELINES_DIR = ROOT_DIR / "baselines"
THRESHOLDS_PATH = ROOT_DIR / "configs" / "thresholds.yaml"
STATIC_DASHBOARD = Path(__file__).resolve().parent / "static" / "dashboard.html"

app = FastAPI(
    title="LLM Evaluation & Regression Framework",
    version="0.1.0",
    description="Local API wrapping EleutherAI/lm-evaluation-harness, Ragas, and Prometheus metrics.",
)


class EvaluateRequest(BaseModel):
    job_config: str = "configs/job_baseline.yaml"
    dataset_path: str = "datasets/api_docs_v1/enriched_bm25_k3.jsonl"
    config_name: str = "api_run"
    use_judge: bool = True


_JOBS: dict[str, dict[str, Any]] = {}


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
    _JOBS[job_id]["status"] = "running"
    job_path = ROOT_DIR / req.job_config
    dataset_path = ROOT_DIR / req.dataset_path
    out_dir = RESULTS_DIR / req.config_name
    try:
        subprocess.run(
            ["lm-eval", "run", "--config", str(job_path)],
            cwd=str(ROOT_DIR),
            check=True,
        )
        samples = _find_latest(out_dir, "samples_*.jsonl")
        if samples is None:
            raise FileNotFoundError(f"No samples_*.jsonl found in {out_dir}")
        job_cfg = yaml.safe_load(job_path.read_text(encoding="utf-8")) or {}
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
        _JOBS[job_id]["status"] = "completed"
        _JOBS[job_id]["run_id"] = report.run_id
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as exc:
        _JOBS[job_id]["status"] = "failed"
        _JOBS[job_id]["error"] = str(exc)


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "results_dir": str(RESULTS_DIR), "runs_count": len(_load_all_runs())}


@app.post("/evaluate", status_code=202)
def trigger_evaluation(req: EvaluateRequest, background_tasks: BackgroundTasks) -> dict[str, Any]:
    job_path = ROOT_DIR / req.job_config
    if not job_path.exists():
        raise HTTPException(status_code=404, detail=f"Job config not found: {req.job_config}")
    job_id = f"job-{len(_JOBS) + 1:04d}"
    _JOBS[job_id] = {"job_id": job_id, "status": "queued", "config_name": req.config_name}
    background_tasks.add_task(_execute_lm_eval_job, job_id, req)
    return _JOBS[job_id]


@app.get("/jobs/{job_id}")
def get_job_status(job_id: str) -> dict[str, Any]:
    job = _JOBS.get(job_id)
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


@app.get("/compare", response_model=GateResult)
def compare_runs(candidate: str, baseline: str | None = None) -> GateResult:
    runs = {r.run_id: r for r in _load_all_runs()}
    by_name = {r.config_name: r for r in runs.values()}

    cand_report = runs.get(candidate) or by_name.get(candidate)
    if cand_report is None:
        raise HTTPException(status_code=404, detail=f"Candidate run not found: {candidate}")

    base_report: RunReport | None = None
    if baseline:
        base_report = runs.get(baseline) or by_name.get(baseline)
        if base_report is None:
            raise HTTPException(status_code=404, detail=f"Baseline run not found: {baseline}")
    else:
        default_base = BASELINES_DIR / "main.json"
        if default_base.exists():
            base_report = RunReport.model_validate(json.loads(default_base.read_text(encoding="utf-8")))

    thresholds = yaml.safe_load(THRESHOLDS_PATH.read_text(encoding="utf-8")) or {}
    result = compare_reports(base_report, cand_report, thresholds)
    for chk in result.checks:
        if not chk.passed:
            EVAL_GATE_FAILURES_TOTAL.labels(
                metric=chk.metric, config_name=cand_report.config_name
            ).inc()
    return result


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
