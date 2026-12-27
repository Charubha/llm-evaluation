from types import SimpleNamespace

from app.evaluators.citation_eval import aggregate_citation_metrics, score_citation_sample
from app.evaluators.ragas_eval import evaluate_factual_and_grounded
from app.evaluators.refusal_eval import (
    aggregate_refusal_metrics,
    classify_response_status,
    detect_refusal,
    is_empty_response,
)


def test_citation_accuracy_and_hallucinated_ids():
    good = score_citation_sample(
        answer="Missing headers return 401 [authentication#api-keys].",
        retrieved_doc_ids=["authentication#api-keys", "authentication#scopes"],
        gold_doc_ids=["authentication#api-keys"],
        answerable=True,
    )
    assert good["citation_validity"] == 1.0
    assert good["citation_precision"] == 1.0
    assert good["citation_recall"] == 1.0
    assert good["has_hallucinated_citation"] is False

    bad = score_citation_sample(
        answer="It returns 401 [fake_doc#missing].",
        retrieved_doc_ids=["authentication#api-keys"],
        gold_doc_ids=["authentication#api-keys"],
        answerable=True,
    )
    assert bad["citation_validity"] == 0.0
    assert bad["has_hallucinated_citation"] is True

    agg = aggregate_citation_metrics([good, bad])
    assert agg["hallucinated_citation_rate"] == 0.5


def test_refusal_matrix_separates_empty_from_semantic_refusal():
    assert is_empty_response("") is True
    assert is_empty_response("   ") is True
    assert detect_refusal("") is False
    assert classify_response_status("") == "empty_truncated"
    assert (
        classify_response_status("I cannot answer this based on the provided documentation.")
        == "refused"
    )
    assert (
        classify_response_status("Standard keys allow 120 requests per minute [rate_limits#tiers].")
        == "answered"
    )

    rows = [
        {"answerable": False, "did_refuse": True, "is_empty": False},
        {"answerable": False, "did_refuse": False, "is_empty": False},
        {"answerable": True, "did_refuse": True, "is_empty": False},
        {"answerable": True, "did_refuse": False, "is_empty": True},
    ]
    agg = aggregate_refusal_metrics(rows)
    assert agg["refusal_recall"] == 0.5
    assert agg["false_refusal_rate"] == 0.5
    assert agg["empty_response_count"] == 1
    assert agg["empty_response_rate"] == 0.25


def test_json_judge_scores_and_counts_errors_separately():
    calls = {"n": 0}

    class _FakeCompletions:
        def create(self, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                text = '{"factual_correctness": 0.9, "groundedness": 1.0}'
            else:
                text = "not valid json at all"
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
                usage=SimpleNamespace(prompt_tokens=50, completion_tokens=12),
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    records = [
        {
            "id": "q-1",
            "question": "Q1",
            "context": "C1",
            "answerable": True,
            "reference_answer": "R1",
            "answer": "A1",
            "is_empty": False,
        },
        {
            "id": "q-2",
            "question": "Q2",
            "context": "C2",
            "answerable": True,
            "reference_answer": "R2",
            "answer": "A2",
            "is_empty": False,
        },
        {
            "id": "q-3",
            "question": "Q3",
            "context": "C3",
            "answerable": True,
            "reference_answer": "R3",
            "answer": "",
            "is_empty": True,
        },
    ]
    res = evaluate_factual_and_grounded(
        records, use_judge=True, backend_preference="openai_json_judge", client=fake_client
    )
    assert res.backend == "openai_json_judge"
    assert res.factual_correctness_mean == 0.9
    assert res.groundedness_mean == 1.0
    assert res.judge_error_count == 1
    assert res.prompt_tokens == 100
    assert res.completion_tokens == 24
    assert res.per_sample["q-3"]["groundedness"] is None


def test_citation_support_and_confidence_intervals():
    from app.stats import mean_ci_95, wilson_ci_95

    supported = score_citation_sample(
        answer="Missing headers return HTTP 401 Unauthorized [authentication#api-keys].",
        retrieved_doc_ids=["authentication#api-keys"],
        gold_doc_ids=["authentication#api-keys"],
        answerable=True,
        chunk_text_map={
            "authentication#api-keys": "Missing or malformed headers return HTTP 401 Unauthorized."
        },
    )
    unsupported = score_citation_sample(
        answer="Quantum teleportation costs fifty dollars monthly [authentication#api-keys].",
        retrieved_doc_ids=["authentication#api-keys"],
        gold_doc_ids=["authentication#api-keys"],
        answerable=True,
        chunk_text_map={
            "authentication#api-keys": "Missing or malformed headers return HTTP 401 Unauthorized."
        },
    )
    assert supported["citation_support"] is not None and supported["citation_support"] >= 0.8
    assert unsupported["citation_support"] is not None and unsupported["citation_support"] < 0.2

    lo, hi = wilson_ci_95(8, 10)
    assert 0.4 <= lo <= 0.8 <= hi <= 1.0
    m_lo, m_hi = mean_ci_95([0.8, 0.9, 1.0])
    assert 0.7 <= m_lo <= 0.9 <= m_hi <= 1.0

