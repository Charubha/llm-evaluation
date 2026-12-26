"""Pure-Python BM25 / TF-IDF RAG context builder and dataset manifest hasher.

Prepares deterministic, context-enriched JSONL files with [doc_id#sec] anchors
so EleutherAI/lm-evaluation-harness can stay pure YAML without monkey-patching.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

from app.schemas import CorpusChunk, EnrichedSample, QASample

TOKEN_RE = re.compile(r"[a-z0-9_/-]+")
STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "i", "in", "is", "it", "long", "many", "much",
        "my", "of", "on", "or", "should", "the", "this", "to", "what", "when",
        "which", "with",
    }
)


def tokenize(text: str) -> list[str]:
    return [tok for tok in TOKEN_RE.findall(text.lower()) if tok not in STOPWORDS]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def load_corpus_chunks(
    corpus_dir: Path, chunk_size: int = 300, chunk_overlap: int = 40
) -> list[CorpusChunk]:
    """Parse Markdown docs using `## section` headings as deterministic [doc_id#sec] anchors."""
    chunks: list[CorpusChunk] = []
    for md_path in sorted(corpus_dir.glob("*.md")):
        doc_id = md_path.stem
        content = md_path.read_text(encoding="utf-8")
        current_sec = "overview"
        buffer: list[str] = []

        def flush(
            sec: str,
            lines: list[str],
            cur_doc_id: str = doc_id,
            cur_file: str = md_path.name,
        ) -> None:
            text = "\n".join(lines).strip()
            if not text:
                return
            words = text.split()
            if chunk_size <= 0 or len(words) <= chunk_size:
                chunks.append(
                    CorpusChunk(
                        doc_id=cur_doc_id,
                        section=sec,
                        chunk_id=f"{cur_doc_id}#{sec}",
                        text=text,
                        source_file=cur_file,
                    )
                )
                return
            step = max(1, chunk_size - max(0, chunk_overlap))
            for idx, start in enumerate(range(0, len(words), step)):
                piece = " ".join(words[start : start + chunk_size]).strip()
                if not piece:
                    continue
                cid = f"{cur_doc_id}#{sec}" if idx == 0 else f"{cur_doc_id}#{sec}-{idx + 1}"
                chunks.append(
                    CorpusChunk(
                        doc_id=cur_doc_id,
                        section=sec,
                        chunk_id=cid,
                        text=piece,
                        source_file=cur_file,
                    )
                )

        for raw_line in content.splitlines():
            line = raw_line.strip()
            if line.startswith("## "):
                flush(current_sec, buffer)
                current_sec = re.sub(r"[^a-z0-9-]+", "-", line[3:].strip().lower()).strip("-")
                buffer = []
            elif line.startswith("# "):
                continue
            else:
                buffer.append(raw_line)
        flush(current_sec, buffer)
    return chunks


class BM25Retriever:
    """Lightweight, deterministic Okapi BM25 retriever (zero external dependencies)."""

    def __init__(self, chunks: list[CorpusChunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.docs_tokens = [tokenize(f"{c.chunk_id.replace('#', ' ')} {c.text}") for c in chunks]
        self.doc_freqs = [Counter(tokens) for tokens in self.docs_tokens]
        self.doc_lens = [len(tokens) for tokens in self.docs_tokens]
        self.avgdl = (sum(self.doc_lens) / len(self.doc_lens)) if self.doc_lens else 1.0
        n_docs = len(chunks)
        df: Counter[str] = Counter()
        for counts in self.doc_freqs:
            for term in counts:
                df[term] += 1
        self.idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def retrieve(self, query: str, top_k: int = 3) -> list[tuple[CorpusChunk, float]]:
        q_tokens = tokenize(query)
        scored: list[tuple[int, float]] = []
        for idx, freqs in enumerate(self.doc_freqs):
            score = 0.0
            dl = self.doc_lens[idx]
            denom_norm = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
            for tok in q_tokens:
                tf = freqs.get(tok, 0)
                if tf == 0:
                    continue
                score += self.idf.get(tok, 0.0) * (tf * (self.k1 + 1.0)) / (tf + denom_norm)
            scored.append((idx, score))
        scored.sort(key=lambda item: (-item[1], self.chunks[item[0]].chunk_id))
        return [(self.chunks[idx], round(score, 6)) for idx, score in scored[:top_k]]


class TFIDFRetriever:
    """Deterministic cosine-similarity TF-IDF retriever (zero external dependencies)."""

    def __init__(self, chunks: list[CorpusChunk]) -> None:
        self.chunks = chunks
        docs_tokens = [tokenize(f"{c.chunk_id.replace('#', ' ')} {c.text}") for c in chunks]
        n_docs = len(chunks)
        df: Counter[str] = Counter()
        counts_list = [Counter(tokens) for tokens in docs_tokens]
        for counts in counts_list:
            for term in counts:
                df[term] += 1
        self.idf = {term: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0 for term, freq in df.items()}
        self.doc_vecs: list[dict[str, float]] = []
        self.doc_norms: list[float] = []
        for counts in counts_list:
            total = sum(counts.values()) or 1
            vec = {t: (c / total) * self.idf[t] for t, c in counts.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self.doc_vecs.append(vec)
            self.doc_norms.append(norm)

    def retrieve(self, query: str, top_k: int = 3) -> list[tuple[CorpusChunk, float]]:
        q_counts = Counter(tokenize(query))
        total = sum(q_counts.values()) or 1
        q_vec = {t: (c / total) * self.idf.get(t, 0.0) for t, c in q_counts.items() if t in self.idf}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
        scored: list[tuple[int, float]] = []
        for idx, d_vec in enumerate(self.doc_vecs):
            dot = sum(val * d_vec.get(term, 0.0) for term, val in q_vec.items())
            sim = dot / (q_norm * self.doc_norms[idx]) if dot else 0.0
            scored.append((idx, sim))
        scored.sort(key=lambda item: (-item[1], self.chunks[item[0]].chunk_id))
        return [(self.chunks[idx], round(score, 6)) for idx, score in scored[:top_k]]


def build_retriever(method: str, chunks: list[CorpusChunk]) -> BM25Retriever | TFIDFRetriever:
    normalized = method.strip().lower()
    if normalized == "bm25":
        return BM25Retriever(chunks)
    if normalized == "tfidf":
        return TFIDFRetriever(chunks)
    raise ValueError(f"Unsupported retrieval method: {method!r}. Expected 'bm25' or 'tfidf'.")


def load_qa_samples(path: Path) -> list[QASample]:
    samples: list[QASample] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            samples.append(QASample.model_validate(json.loads(line)))
    return samples


def format_context(retrieved: list[tuple[CorpusChunk, float]]) -> str:
    parts = [f"[{chunk.chunk_id}]\n{chunk.text}" for chunk, _ in retrieved]
    return "\n\n".join(parts)


def prepare_dataset(
    corpus_dir: Path,
    raw_qa_path: Path,
    out_path: Path,
    method: str = "bm25",
    chunk_size: int = 300,
    chunk_overlap: int = 40,
    top_k: int = 3,
) -> list[EnrichedSample]:
    chunks = load_corpus_chunks(corpus_dir, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    retriever = build_retriever(method, chunks)
    qa_samples = load_qa_samples(raw_qa_path)

    enriched: list[EnrichedSample] = []
    for sample in qa_samples:
        t0 = time.perf_counter()
        hits = retriever.retrieve(sample.question, top_k=top_k)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        enriched.append(
            EnrichedSample(
                **sample.model_dump(),
                context=format_context(hits),
                retrieved_doc_ids=[c.chunk_id for c, _ in hits],
                retrieved_chunks=[
                    {"chunk_id": c.chunk_id, "text": c.text, "score": str(s)} for c, s in hits
                ],
                retrieval_method=method,
                retrieval_latency_ms=elapsed_ms,
            )
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in enriched:
            f.write(json.dumps(row.model_dump(), ensure_ascii=False) + "\n")
    return enriched


def compute_retrieval_recall(enriched: list[EnrichedSample]) -> float:
    answerable = [s for s in enriched if s.answerable and s.gold_doc_ids]
    if not answerable:
        return 0.0
    hits = sum(1 for s in answerable if set(s.gold_doc_ids) & set(s.retrieved_doc_ids))
    return round(hits / len(answerable), 4)


def write_manifest(dataset_dir: Path, version: str = "api_docs_v1") -> dict:
    raw_path = dataset_dir / "raw_qa.jsonl"
    samples = load_qa_samples(raw_path)
    files: dict[str, dict[str, object]] = {}
    for jsonl in sorted(dataset_dir.glob("*.jsonl")):
        files[jsonl.name] = {
            "sha256": sha256_file(jsonl),
            "bytes": jsonl.stat().st_size,
        }
    manifest = {
        "version": version,
        "total_samples": len(samples),
        "answerable_count": sum(1 for s in samples if s.answerable),
        "unanswerable_count": sum(1 for s in samples if not s.answerable),
        "files": files,
    }
    manifest_path = dataset_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_manifest(dataset_file: Path, manifest_path: Path) -> str:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest["files"].get(dataset_file.name, {}).get("sha256")
    actual = sha256_file(dataset_file)
    if expected and expected != actual:
        raise ValueError(
            f"Dataset checksum mismatch for {dataset_file.name}: expected {expected}, got {actual}"
        )
    return actual


def main() -> None:
    parser = argparse.ArgumentParser(description="Build RAG-enriched JSONL and manifest.json.")
    parser.add_argument("--corpus", type=Path, default=Path("corpus"))
    parser.add_argument("--raw-qa", type=Path, default=Path("datasets/api_docs_v1/raw_qa.jsonl"))
    parser.add_argument(
        "--out", type=Path, default=Path("datasets/api_docs_v1/enriched_bm25_k3.jsonl")
    )
    parser.add_argument("--method", choices=["bm25", "tfidf"], default="bm25")
    parser.add_argument("--chunk-size", type=int, default=300)
    parser.add_argument("--chunk-overlap", type=int, default=40)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--write-manifest", action="store_true")
    parser.add_argument("--smoke-out", type=Path, default=None)
    args = parser.parse_args()

    enriched = prepare_dataset(
        corpus_dir=args.corpus,
        raw_qa_path=args.raw_qa,
        out_path=args.out,
        method=args.method,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        top_k=args.top_k,
    )
    recall = compute_retrieval_recall(enriched)
    print(f"Wrote {len(enriched)} enriched samples -> {args.out} (retrieval recall@{args.top_k}: {recall:.2%})")

    if args.smoke_out:
        ans = [s for s in enriched if s.answerable][:7]
        unans = [s for s in enriched if not s.answerable][:3]
        args.smoke_out.parent.mkdir(parents=True, exist_ok=True)
        with args.smoke_out.open("w", encoding="utf-8") as f:
            for row in ans + unans:
                f.write(json.dumps(row.model_dump(), ensure_ascii=False) + "\n")
        print(f"Wrote {len(ans) + len(unans)} smoke samples -> {args.smoke_out}")

    if args.write_manifest:
        manifest = write_manifest(args.out.parent)
        print(f"Updated manifest.json ({manifest['total_samples']} total samples)")


if __name__ == "__main__":
    main()
