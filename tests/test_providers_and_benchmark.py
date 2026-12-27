import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import api
from app.benchmark_runner import run_benchmark_target
from app.providers import resolve_provider
from app.schemas import BenchmarkTarget, JudgeTarget

ROOT = Path(__file__).resolve().parents[1]


def test_resolve_provider_validation_and_ollama_keyless(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValueError, match="Unknown provider"):
        resolve_provider("nonexistent")
    with pytest.raises(ValueError, match="Invalid base_url"):
        resolve_provider("custom", base_url="file:///etc/passwd")
    with pytest.raises(ValueError, match="No API key provided"):
        resolve_provider("groq")

    pid, url, key = resolve_provider("ollama")
    assert pid == "ollama"
    assert "localhost:11434" in url
    assert key == "not-needed"

    g_pid, g_url, g_key = resolve_provider("gemini", api_key="AIza-test")
    assert g_pid == "gemini"
    assert "generativelanguage.googleapis.com" in g_url
    assert g_key == "AIza-test"


def test_byok_benchmark_runner_and_secret_redaction(tmp_path: Path):
    secret_cand = "gsk_SUPER_SECRET_CANDIDATE_KEY_123"
    secret_judge = "AIza_SUPER_SECRET_JUDGE_KEY_456"

    def _fake_factory(api_key: str, base_url: str):
        class _FakeCompletions:
            def create(self, **kwargs):
                if api_key == secret_judge:
                    txt = '{"factual_correctness": 0.95, "groundedness": 1.0}'
                elif "Quantum" in kwargs["messages"][0]["content"]:
                    txt = "I cannot answer this based on the provided documentation."
                else:
                    txt = "Missing header returns HTTP 401 [authentication#api-keys]."
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(content=txt),
                            finish_reason="stop",
                        )
                    ],
                    usage=SimpleNamespace(prompt_tokens=110, completion_tokens=20),
                )

        return SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))

    target = BenchmarkTarget(
        label="groq_fast",
        provider="groq",
        model="openai/gpt-oss-20b",
        api_key=secret_cand,
        prompt_version="v2",
        rag_method="bm25",
        top_k=3,
    )
    judge = JudgeTarget(provider="gemini", model="gemini-2.5-flash", api_key=secret_judge)
    results_dir = tmp_path / "results"
    report = run_benchmark_target(
        target=target,
        corpus_dir=ROOT / "corpus",
        raw_qa_path=ROOT / "datasets" / "api_docs_v1" / "dev_smoke.jsonl",
        results_dir=results_dir,
        limit=4,
        run_judge=True,
        judge=judge,
        client_factory=_fake_factory,
    )
    assert report.model == "groq:openai/gpt-oss-20b"
    assert report.scores.judge_backend == "gemini:openai_json_judge"
    assert report.scores.candidate_tokens_recorded is True
    assert report.scores.avg_latency_ms is not None
    assert report.scores.factual_correctness_mean == 0.95

    saved = next(results_dir.rglob("scores.json")).read_text(encoding="utf-8")
    assert secret_cand not in saved
    assert secret_judge not in saved
    assert json.loads(saved)["run_id"] == report.run_id


def test_platform_and_provider_endpoints(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(api, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(api, "JOBS_DB_PATH", tmp_path / "jobs.db")

    class _FakeModels:
        def list(self):
            return SimpleNamespace(
                data=[SimpleNamespace(id="model-b"), SimpleNamespace(id="model-a")]
            )

    monkeypatch.setattr(
        api,
        "_create_openai_client",
        lambda api_key, base_url: SimpleNamespace(models=_FakeModels()),
    )

    client = TestClient(api.app)
    assert "LLM Eval Studio" in client.get("/platform").text
    provs = client.get("/providers").json()
    ids = {p["id"] for p in provs}
    assert {"inferway", "gemini", "groq", "openai", "openrouter", "ollama", "custom"} <= ids

    res = client.post("/providers/models", json={"provider": "groq", "api_key": "gsk_temp"})
    assert res.status_code == 200
    body = res.json()
    assert body["models"] == ["model-a", "model-b"]
    assert "gsk_temp" not in json.dumps(body)

    bad = client.post(
        "/providers/models", json={"provider": "custom", "base_url": "ftp://bad-url"}
    )
    assert bad.status_code == 400


def test_per_provider_sla_latency_ceilings():
    from app.comparator import compare_reports
    from app.schemas import MetricScores, RunReport

    thresholds = {
        "required_metrics": ["citation_precision"],
        "ceilings": {"p95_latency_ms": 15000.0},
        "provider_ceilings": {
            "groq": {"p95_latency_ms": 2000.0},
            "inferway": {"p95_latency_ms": 45000.0},
        },
    }

    def _mk(model: str, p95: float) -> RunReport:
        return RunReport(
            run_id="r1",
            timestamp="2026-12-27T00:00:00Z",
            config_name="c1",
            dataset_sha256="abc",
            model=model,
            task_name="t1",
            scores=MetricScores(citation_precision=1.0, p95_latency_ms=p95),
        )

    assert compare_reports(None, _mk("groq:gpt-oss-20b", 337.0), thresholds).passed is True
    assert compare_reports(None, _mk("groq:gpt-oss-20b", 3000.0), thresholds).passed is False
    assert compare_reports(None, _mk("inferway:qwen4", 39684.0), thresholds).passed is True
    assert compare_reports(None, _mk("inferway:qwen4", 50000.0), thresholds).passed is False
    assert compare_reports(None, _mk("other:model", 20000.0), thresholds).passed is False

