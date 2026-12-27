"""Export sanitized evaluation run snapshots for GitHub Pages (zero secrets)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_SRC = ROOT / "src" / "app" / "static" / "dashboard.html"
DOCS_DIR = ROOT / "docs"
DATA_OUT = DOCS_DIR / "data" / "runs.json"
INDEX_OUT = DOCS_DIR / "index.html"


def _normalize_legacy_run(data: dict) -> dict:
    """Backfill new schema fields on older saved runs cleanly without altering raw scores."""
    scores = data.setdefault("scores", {})
    per_sample = data.get("per_sample") or []
    empty_count = sum(1 for r in per_sample if not str(r.get("answer") or "").strip())
    if "empty_response_count" not in scores:
        scores["empty_response_count"] = empty_count
    if "empty_response_rate" not in scores:
        scores["empty_response_rate"] = round(empty_count / max(1, len(per_sample)), 4)
    if "judge_backend" not in scores:
        scores["judge_backend"] = "openai_json_judge"
    if "candidate_tokens_recorded" not in scores:
        scores["candidate_tokens_recorded"] = False
    for row in per_sample:
        if "status" not in row:
            ans = str(row.get("answer") or "").strip()
            row["status"] = "empty_truncated" if not ans else ("refused" if row.get("did_refuse") else "answered")
    return data


def export_pages() -> int:
    seen: dict[str, dict] = {}
    sources: list[Path] = []
    baseline_main = ROOT / "baselines" / "main.json"
    if baseline_main.exists():
        sources.append(baseline_main)
    results_dir = ROOT / "results"
    if results_dir.exists():
        sources.extend(sorted(results_dir.rglob("scores.json")))

    for path in sources:
        data = _normalize_legacy_run(json.loads(path.read_text(encoding="utf-8")))
        run_id = data.get("run_id")
        empty_rate = (data.get("scores") or {}).get("empty_response_rate", 0.0)
        # Exclude completely failed provider outage runs (100% empty) from public leaderboard
        if empty_rate >= 1.0:
            continue
        if run_id and run_id not in seen:
            seen[run_id] = data

    runs = sorted(seen.values(), key=lambda r: r.get("timestamp", ""), reverse=True)
    DATA_OUT.parent.mkdir(parents=True, exist_ok=True)
    DATA_OUT.write_text(json.dumps(runs, indent=2) + "\n", encoding="utf-8")

    html = DASHBOARD_SRC.read_text(encoding="utf-8")
    static_snippet = '<script>window.STATIC_DATA_URL = "./data/runs.json";</script>\n  <script>'
    html = html.replace("<script>", static_snippet, 1)
    INDEX_OUT.write_text(html, encoding="utf-8")
    return len(runs)


if __name__ == "__main__":
    count = export_pages()
    print(f"Exported {count} run(s) -> {DATA_OUT} and {INDEX_OUT}")
