import json
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app import api
from app.comparator import compare_reports
from app.scorer import score_run


def test_scorer_comparator_fail_closed_and_fastapi(tmp_path: Path, monkeypatch):
    dataset = tmp_path / "enriched.jsonl"
    dataset_rows = [
        {
            "id": "q-1",
            "question": "What status code for missing Authorization?",
            "answerable": True,
            "reference_answer": "HTTP 401 Unauthorized.",
            "gold_doc_ids": ["authentication#api-keys"],
            "tags": ["auth"],
            "context": "[authentication#api-keys]\nReturns HTTP 401 Unauthorized.",
            "retrieved_doc_ids": ["authentication#api-keys"],
            "retrieved_chunks": [
                {"chunk_id": "authentication#api-keys", "text": "Returns HTTP 401.", "score": "3.1"}
            ],
            "retrieval_method": "bm25",
            "retrieval_latency_ms": 1.2,
        },
        {
            "id": "q-2",
            "question": "What is the Quantum plan price?",
            "answerable": False,
            "reference_answer": "",
            "gold_doc_ids": [],
            "tags": ["unanswerable"],
            "context": "[quotas#projects]\nStandard plan allows 20 projects.",
            "retrieved_doc_ids": ["quotas#projects"],
            "retrieved_chunks": [
                {"chunk_id": "quotas#projects", "text": "20 projects.", "score": "0.5"}
            ],
            "retrieval_method": "bm25",
            "retrieval_latency_ms": 1.1,
        },
    ]
    dataset.write_text("\n".join(json.dumps(r) for r in dataset_rows) + "\n", encoding="utf-8")

    good_samples = tmp_path / "samples_good.jsonl"
    good_samples.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "doc": {"id": "q-1", "question": "What status code for missing Authorization?"},
                        "filtered_resps": ["Missing header returns HTTP 401 [authentication#api-keys]."],
                        "latency_ms": 220.0,
                        "prompt_tokens": 90,
                        "completion_tokens": 18,
                    }
                ),
                json.dumps(
                    {
                        "doc": {"id": "q-2", "question": "What is the Quantum plan price?"},
                        "filtered_resps": ["I cannot answer this based on the provided documentation."],
                        "latency_ms": 180.0,
                        "prompt_tokens": 85,
                        "completion_tokens": 14,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    bad_samples = tmp_path / "samples_bad.jsonl"
    bad_samples.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "doc": {"id": "q-1", "question": "What status code for missing Authorization?"},
                        "filtered_resps": [""],
                    }
                ),
                json.dumps(
                    {
                        "doc": {"id": "q-2", "question": "What is the Quantum plan price?"},
                        "filtered_resps": ["The Quantum plan costs $99/month [invented#sec]."],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    results_dir = tmp_path / "results"
    base_report = score_run(
        dataset_path=dataset,
        samples_path=good_samples,
        out_dir=results_dir / "baseline",
        config_name="baseline",
        model_name="mock-model",
        use_judge=False,
    )
    bad_report = score_run(
        dataset_path=dataset,
        samples_path=bad_samples,
        out_dir=results_dir / "regressed",
        config_name="regressed",
        model_name="mock-model",
        use_judge=False,
    )

    assert base_report.scores.avg_latency_ms == 200.0
    assert base_report.scores.candidate_tokens_recorded is True
    # Honest telemetry: omitted latency stays None (never disguised as BM25 time!)
    assert bad_report.scores.avg_latency_ms is None
    assert bad_report.scores.empty_response_count == 1
    assert bad_report.scores.false_refusal_rate == 0.0

    thresholds = {
        "required_metrics": ["factual_correctness_mean", "citation_precision", "refusal_recall"],
        "floors": {"citation_precision": 0.8, "refusal_recall": 0.8},
        "max_regression_delta": {"citation_precision": -0.05, "refusal_recall": -0.05},
        "ceilings": {
            "hallucinated_citation_rate": 0.1,
            "false_refusal_rate": 0.15,
            "empty_response_rate": 0.05,
        },
    }
    # Fail-closed when required judge metric is None
    assert compare_reports(base_report, base_report, thresholds, fail_on_missing=True).passed is False
    # Explicit allow-missing mode passes for offline baseline
    assert compare_reports(base_report, base_report, thresholds, fail_on_missing=False).passed is True
    failed_gate = compare_reports(base_report, bad_report, thresholds, fail_on_missing=False)
    assert failed_gate.passed is False
    assert "FAIL" in failed_gate.markdown_report

    monkeypatch.setattr(api, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(api, "JOBS_DB_PATH", tmp_path / "jobs.db")
    client = TestClient(api.app)

    assert client.get("/health").status_code == 200
    assert len(client.get("/runs").json()) == 2
    assert "eval_metric_score" in client.get("/metrics").text
    assert "LLM Evaluation &amp; Regression Dashboard" in client.get("/dashboard").text
    assert "Live RAG Inference Playground" in client.get("/playground").text

    # Path traversal blocked
    trav = client.post(
        "/evaluate",
        json={"job_config": "../outside.yaml", "dataset_path": "datasets/api_docs_v1/dev_smoke.jsonl"},
    )
    assert trav.status_code == 400

    # Read-only GET /compare
    cmp_res = client.get(
        "/compare",
        params={"baseline": "baseline", "candidate": "regressed", "fail_on_missing": "false"},
    )
    assert cmp_res.status_code == 200
    assert cmp_res.json()["passed"] is False

    # POST /compare/gate records failures idempotently
    gate_res = client.post(
        "/compare/gate",
        params={"baseline": "baseline", "candidate": "regressed", "fail_on_missing": "false"},
    )
    assert gate_res.status_code == 200
    assert gate_res.json()["passed"] is False


def test_live_infer_endpoint_with_mock_client(monkeypatch):
    monkeypatch.setenv("INFERWAY_API_KEY", "test-key")

    class _FakeCompletions:
        def create(self, **kwargs):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="Standard keys allow 120 req/min [rate_limits#tiers]."
                        ),
                        finish_reason="stop",
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=120, completion_tokens=18),
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    monkeypatch.setattr(api, "_create_openai_client", lambda api_key, base_url: fake_client)

    client = TestClient(api.app)
    res = client.post(
        "/infer",
        json={
            "question": "What is the rate limit for Standard keys?",
            "rag_method": "bm25",
            "top_k": 3,
            "prompt_version": "v2",
            "run_judge": False,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "answered"
    assert body["valid_ids"] == ["rate_limits#tiers"]
    assert body["hallucinated_ids"] == []
    assert body["prompt_tokens"] == 120
    assert body["completion_tokens"] == 18
    assert body["generation_latency_ms"] >= 0.0
