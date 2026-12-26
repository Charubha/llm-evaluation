from app.evaluators.citation_eval import aggregate_citation_metrics, score_citation_sample
from app.evaluators.refusal_eval import aggregate_refusal_metrics, detect_refusal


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


def test_refusal_matrix_prevents_always_refuse_gaming():
    assert detect_refusal("I cannot answer this based on the provided documentation.") is True
    assert detect_refusal("Standard keys allow 120 requests per minute [rate_limits#tiers].") is False

    rows = [
        {"answerable": False, "did_refuse": True},
        {"answerable": False, "did_refuse": False},
        {"answerable": True, "did_refuse": True},
        {"answerable": True, "did_refuse": False},
    ]
    agg = aggregate_refusal_metrics(rows)
    assert agg["refusal_recall"] == 0.5
    assert agg["false_refusal_rate"] == 0.5
