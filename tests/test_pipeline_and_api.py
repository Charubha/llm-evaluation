import json
from pathlib import Path

from fastapi.testclient import TestClient

from app import api
from app.comparator import compare_reports
from app.scorer import score_run


def test_scorer_comparator_and_fastapi(tmp_path: Path, monkeypatch):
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

    # Simulate lm-eval --log_samples JSONL format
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
                        "filtered_resps": ["It returns 401 [invented#section]."],
                        "latency_ms": 210.0,
                    }
                ),
                json.dumps(
                    {
                        "doc": {"id": "q-2", "question": "What is the Quantum plan price?"},
                        "filtered_resps": ["The Quantum plan costs $99/month."],
                        "latency_ms": 190.0,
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

    thresholds = {
        "floors": {"citation_precision": 0.8, "refusal_recall": 0.8},
        "max_regression_delta": {"citation_precision": -0.05, "refusal_recall": -0.05},
        "ceilings": {"hallucinated_citation_rate": 0.1, "false_refusal_rate": 0.15},
    }
    assert compare_reports(base_report, base_report, thresholds).passed is True
    failed_gate = compare_reports(base_report, bad_report, thresholds)
    assert failed_gate.passed is False
    assert "FAIL" in failed_gate.markdown_report

    monkeypatch.setattr(api, "RESULTS_DIR", results_dir)
    client = TestClient(api.app)
    assert client.get("/health").status_code == 200
    assert len(client.get("/runs").json()) == 2
    assert "eval_metric_score" in client.get("/metrics").text
    assert "LLM Eval Dashboard" in client.get("/dashboard").text
    cmp_res = client.get("/compare", params={"baseline": "baseline", "candidate": "regressed"})
    assert cmp_res.status_code == 200
    assert cmp_res.json()["passed"] is False
