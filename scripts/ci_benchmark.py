"""CI multi-provider benchmark runner using available GitHub Actions secrets.

Automatically benchmarks Groq, Inferway, and/or Gemini (whichever secrets exist),
prefers a neutral judge when 2+ providers are available, writes a clean Markdown
comparison table + gate report, and exits non-zero on regression.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import yaml

from app.benchmark_runner import run_benchmark_target
from app.comparator import compare_reports
from app.providers import PROVIDERS
from app.schemas import BenchmarkTarget, JudgeTarget, RunReport

ROOT = Path(__file__).resolve().parents[1]


def _pick_neutral_judge(active: list[str]) -> JudgeTarget | None:
    for preferred in ("gemini", "inferway", "groq"):
        if preferred in active:
            return JudgeTarget(provider=preferred, model=PROVIDERS[preferred].default_model)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CI multi-provider benchmark and gate.")
    parser.add_argument("--providers", required=True, help="Comma-separated provider IDs")
    parser.add_argument("--dataset", type=Path, default=Path("datasets/api_docs_v1/dev_smoke.jsonl"))
    parser.add_argument("--baseline", type=Path, default=Path("baselines/main.json"))
    parser.add_argument("--thresholds", type=Path, default=Path("configs/thresholds.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/ci"))
    parser.add_argument("--out-md", type=Path, default=Path("results/ci/gate_report.md"))
    args = parser.parse_args()

    active = [p.strip().lower() for p in args.providers.split(",") if p.strip() in PROVIDERS]
    if not active:
        print("No valid providers supplied.")
        sys.exit(1)

    judge = _pick_neutral_judge(active)
    reports: list[RunReport] = []
    errors: list[str] = []

    for idx, pid in enumerate(active):
        if idx > 0 and judge and pid == judge.provider:
            # Give the neutral judge's free-tier RPM window a breather before self-generation
            time.sleep(8.0)
        spec = PROVIDERS[pid]
        target = BenchmarkTarget(
            label=f"ci_{pid}",
            provider=pid,
            model=spec.default_model,
            prompt_version="v2",
            rag_method="bm25",
            top_k=3,
            max_tokens=1024,
        )
        try:
            rep = run_benchmark_target(
                target=target,
                corpus_dir=ROOT / "corpus",
                raw_qa_path=args.dataset,
                results_dir=args.out_dir,
                run_judge=True,
                judge=judge,
            )
            reports.append(rep)
        except Exception as exc:  # noqa: BLE001 — keep other CI providers running
            errors.append(f"{pid}:{spec.default_model} -> {exc}")

    lines = [
        "## CI Multi-Provider Benchmark Report",
        "",
        f"- **Dataset**: `{args.dataset}`  |  **Judge**: `{judge.provider}:{judge.model}`" if judge else f"- **Dataset**: `{args.dataset}`",
        "",
        "| Provider / Model | Factual | Grounded | Cit. Prec. | Refusal | False Ref. | Empty | p95 ms | Tokens | Judge Err |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    fmt = lambda v, d=3: "n/a" if v is None else f"{v:.{d}f}"
    for r in reports:
        s = r.scores
        lines.append(
            f"| `{r.model}` | {fmt(s.factual_correctness_mean)} | {fmt(s.groundedness_mean)} | "
            f"{s.citation_precision:.3f} | {s.refusal_recall:.3f} | {s.false_refusal_rate:.3f} | "
            f"{s.empty_response_rate:.3f} | {fmt(s.p95_latency_ms, 0)} | {s.avg_total_tokens:.0f} | "
            f"{s.judge_error_count} |"
        )
    if errors:
        lines.extend(["", "### Provider Errors", *[f"- `{e}`" for e in errors]])

    baseline = None
    if args.baseline.exists():
        import json

        baseline = RunReport.model_validate(json.loads(args.baseline.read_text(encoding="utf-8")))
    thresholds = yaml.safe_load(args.thresholds.read_text(encoding="utf-8")) or {}

    overall_passed = bool(reports)
    for r in reports:
        gate = compare_reports(baseline, r, thresholds, fail_on_missing=True)
        lines.extend(["", f"### Gate — `{r.model}`: **{'PASS' if gate.passed else 'FAIL'}**", "", gate.markdown_report])
        if not gate.passed:
            overall_passed = False

    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    sys.exit(0 if overall_passed else 1)


if __name__ == "__main__":
    main()
