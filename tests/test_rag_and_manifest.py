from pathlib import Path

from app.rag_prep import (
    BM25Retriever,
    TFIDFRetriever,
    compute_retrieval_recall,
    load_corpus_chunks,
    prepare_dataset,
    verify_manifest,
    write_manifest,
)

ROOT = Path(__file__).resolve().parents[1]


def test_bm25_and_tfidf_retrieve_relevant_chunks():
    chunks = load_corpus_chunks(ROOT / "corpus")
    assert len(chunks) >= 30

    bm25_hits = BM25Retriever(chunks).retrieve("rate limit 429 retry header", top_k=3)
    assert any(c.chunk_id.startswith("rate_limits#") for c, _ in bm25_hits)

    tfidf_hits = TFIDFRetriever(chunks).retrieve("webhook HMAC signature", top_k=3)
    assert any(c.chunk_id.startswith("webhooks#") for c, _ in tfidf_hits)


def test_prepare_dataset_and_manifest_roundtrip(tmp_path: Path):
    ds_dir = tmp_path / "api_docs_v1"
    ds_dir.mkdir()
    raw = ROOT / "datasets" / "api_docs_v1" / "raw_qa.jsonl"
    raw_copy = ds_dir / "raw_qa.jsonl"
    raw_copy.write_text(raw.read_text(encoding="utf-8"), encoding="utf-8")

    out = ds_dir / "enriched_bm25_k3.jsonl"
    enriched = prepare_dataset(ROOT / "corpus", raw_copy, out, method="bm25", top_k=3)
    assert len(enriched) == 30
    recall = compute_retrieval_recall(enriched)
    assert recall >= 0.85

    write_manifest(ds_dir)
    digest = verify_manifest(out, ds_dir / "manifest.json")
    assert len(digest) == 64
