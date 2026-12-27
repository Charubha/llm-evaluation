"""Fail-closed baseline comparator and CI quality gate (exit 0 pass, exit 1 fail)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from app.schemas import GateCheck, GateResult, RunReport


def compare_reports(
    baseline: RunReport | None,
    candidate: RunReport,
    thresholds: dict,
    fail_on_missing: bool = True,
) -> GateResult:
    checks: list[GateCheck] = []
    c_scores = candidate.scores.model_dump()
    b_scores = baseline.scores.model_dump() if baseline else {}
    required = set(thresholds.get("required_metrics") or [])

    # 0. Fail-closed check: required metrics must not be None
    if fail_on_missing:
        for metric in sorted(required):
            if c_scores.get(metric) is None:
                checks.append(
                    GateCheck(
                        metric=metric,
                        rule="required",
                        baseline=b_scores.get(metric),
                        candidate=None,
                        delta=None,
                        threshold=0.0,
                        passed=False,
                        message=f"{metric} is missing (judge disabled or errored)",
                    )
                )

    # 1. Absolute floors (higher is better)
    for metric, floor in (thresholds.get("floors") or {}).items():
        val = c_scores.get(metric)
        if val is None:
            continue
        passed = float(val) >= float(floor)
        checks.append(
            GateCheck(
                metric=metric,
                rule="floor",
                baseline=b_scores.get(metric),
                candidate=round(float(val), 4),
                delta=(
                    round(float(val) - float(b_scores[metric]), 4)
                    if b_scores.get(metric) is not None
                    else None
                ),
                threshold=float(floor),
                passed=passed,
                message=f"{metric}={val:.4f} (floor >= {floor:.4f})",
            )
        )

    # 2. Regression deltas vs baseline (negative allowed drop)
    if baseline is not None:
        for metric, max_drop in (thresholds.get("max_regression_delta") or {}).items():
            b_val = b_scores.get(metric)
            c_val = c_scores.get(metric)
            if b_val is None or c_val is None:
                continue
            delta = round(float(c_val) - float(b_val), 4)
            passed = delta >= float(max_drop)
            checks.append(
                GateCheck(
                    metric=metric,
                    rule="delta",
                    baseline=round(float(b_val), 4),
                    candidate=round(float(c_val), 4),
                    delta=delta,
                    threshold=float(max_drop),
                    passed=passed,
                    message=f"{metric} delta={delta:+.4f} (min allowed {max_drop:+.4f})",
                )
            )

    # 3. Ceilings (lower is better) with optional per-provider SLA overrides
    provider_id = (candidate.model.split(":", 1)[0] if ":" in candidate.model else "").lower()
    effective_ceilings = dict(thresholds.get("ceilings") or {})
    provider_overrides = (thresholds.get("provider_ceilings") or {}).get(provider_id) or {}
    effective_ceilings.update(provider_overrides)

    for metric, ceiling in effective_ceilings.items():
        val = c_scores.get(metric)
        if val is None:
            continue
        passed = float(val) <= float(ceiling)
        rule_name = f"ceiling ({provider_id})" if metric in provider_overrides else "ceiling"
        checks.append(
            GateCheck(
                metric=metric,
                rule=rule_name,
                baseline=b_scores.get(metric),
                candidate=round(float(val), 4),
                delta=(
                    round(float(val) - float(b_scores[metric]), 4)
                    if b_scores.get(metric) is not None
                    else None
                ),
                threshold=float(ceiling),
                passed=passed,
                message=f"{metric}={val:.4f} ({rule_name} <= {ceiling:.4f})",
            )
        )

    overall_passed = all(c.passed for c in checks) if checks else (not fail_on_missing)
    md = render_gate_markdown(
        overall_passed, baseline.run_id if baseline else None, candidate.run_id, checks
    )
    return GateResult(
        passed=overall_passed,
        baseline_run_id=baseline.run_id if baseline else None,
        candidate_run_id=candidate.run_id,
        checks=checks,
        markdown_report=md,
    )


def render_gate_markdown(
    passed: bool, baseline_id: str | None, candidate_id: str, checks: list[GateCheck]
) -> str:
    status = "PASS" if passed else "FAIL"
    lines = [
        f"## Quality Gate: {status}",
        "",
        f"- **Baseline**: `{baseline_id or 'none'}`",
        f"- **Candidate**: `{candidate_id}`",
        "",
        "| Metric | Rule | Baseline | Candidate | Delta | Threshold | Status |",
        "|---|---|---:|---:|---:|---:|:---:|",
    ]
    fmt = lambda v: "n/a" if v is None else f"{v:.4f}"
    fmt_d = lambda v: "n/a" if v is None else f"{v:+.4f}"
    for c in checks:
        mark = "PASS" if c.passed else "FAIL"
        lines.append(
            f"| `{c.metric}` | {c.rule} | {fmt(c.baseline)} | {fmt(c.candidate)} | {fmt_d(c.delta)} | {c.threshold:.4f} | {mark} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare candidate scores.json against baseline.")
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--thresholds", type=Path, default=Path("configs/thresholds.yaml"))
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument(
        "--allow-missing-judge",
        action="store_true",
        help="Skip missing required judge metrics instead of failing closed.",
    )
    args = parser.parse_args()

    baseline = (
        RunReport.model_validate(json.loads(args.baseline.read_text(encoding="utf-8")))
        if args.baseline and args.baseline.exists()
        else None
    )
    candidate = RunReport.model_validate(json.loads(args.candidate.read_text(encoding="utf-8")))
    thresholds = yaml.safe_load(args.thresholds.read_text(encoding="utf-8")) or {}

    result = compare_reports(
        baseline, candidate, thresholds, fail_on_missing=not args.allow_missing_judge
    )
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(result.markdown_report, encoding="utf-8")
    print(result.markdown_report)
    sys.exit(0 if result.passed else 1)


if __name__ == "__main__":
    main()
