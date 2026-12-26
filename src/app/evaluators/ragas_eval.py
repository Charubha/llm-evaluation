"""Isolated Ragas wrapper for factual correctness & groundedness (Faithfulness).

Keeps Ragas version quirks isolated in one file. Uses Inferway's OpenAI-compatible
endpoint when enabled, and tracks judge errors separately instead of scoring 0.0.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
from dataclasses import dataclass
from typing import Any

from openai import OpenAI, OpenAIError

logger = logging.getLogger(__name__)


@dataclass
class RagasResult:
    factual_correctness_mean: float | None
    groundedness_mean: float | None
    per_sample: dict[str, dict[str, float | None]]
    judge_error_count: int
    prompt_tokens: int
    completion_tokens: int
    backend: str


def _extract_json_object(text: str) -> dict[str, Any]:
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not match:
        raise ValueError("Judge response did not contain a JSON object")
    return json.loads(match.group(0))


def _clamp_score(value: Any) -> float:
    num = float(value)
    return max(0.0, min(1.0, round(num, 4)))


def _evaluate_with_ragas_library(
    records: list[dict[str, Any]],
    api_key: str,
    base_url: str,
    judge_model: str,
) -> RagasResult | None:
    """Attempt native Ragas EvaluationDataset scoring if compatible Ragas version is present."""
    try:
        from langchain_openai import ChatOpenAI  # type: ignore[import-not-found]
        from ragas import EvaluationDataset, SingleTurnSample, evaluate  # type: ignore[import-not-found]
        from ragas.llms import LangchainLLMWrapper  # type: ignore[import-not-found]
        from ragas.metrics import FactualCorrectness, Faithfulness  # type: ignore[import-not-found]
    except ImportError:
        return None

    try:
        llm = LangchainLLMWrapper(
            ChatOpenAI(model=judge_model, api_key=api_key, base_url=base_url, temperature=0.0)
        )
        samples = [
            SingleTurnSample(
                user_input=r["question"],
                response=r["answer"],
                retrieved_contexts=[c["text"] for c in r.get("retrieved_chunks", [])] or [r["context"]],
                reference=r["reference_answer"],
            )
            for r in records
            if r["answerable"] and r["reference_answer"]
        ]
        if not samples:
            return RagasResult(None, None, {}, 0, 0, 0, "ragas")

        ds = EvaluationDataset(samples=samples)
        result = evaluate(dataset=ds, metrics=[Faithfulness(), FactualCorrectness()], llm=llm)
        df = result.to_pandas()
        per_sample: dict[str, dict[str, float | None]] = {}
        ans_records = [r for r in records if r["answerable"] and r["reference_answer"]]
        faith_vals: list[float] = []
        fact_vals: list[float] = []
        errors = 0

        for idx, rec in enumerate(ans_records):
            row = df.iloc[idx]
            f_val = row.get("faithfulness")
            c_val = row.get("factual_correctness") or row.get("factual_correctness(mode=f1)")
            f_num = (
                None
                if f_val is None or (isinstance(f_val, float) and math.isnan(f_val))
                else _clamp_score(f_val)
            )
            c_num = (
                None
                if c_val is None or (isinstance(c_val, float) and math.isnan(c_val))
                else _clamp_score(c_val)
            )
            if f_num is None or c_num is None:
                errors += 1
            else:
                faith_vals.append(f_num)
                fact_vals.append(c_num)
            per_sample[rec["id"]] = {
                "groundedness": f_num,
                "factual_correctness": c_num,
            }

        return RagasResult(
            factual_correctness_mean=round(sum(fact_vals) / len(fact_vals), 4) if fact_vals else None,
            groundedness_mean=round(sum(faith_vals) / len(faith_vals), 4) if faith_vals else None,
            per_sample=per_sample,
            judge_error_count=errors,
            prompt_tokens=0,
            completion_tokens=0,
            backend="ragas",
        )
    except (OSError, ValueError, RuntimeError, OpenAIError) as exc:
        logger.warning("Ragas evaluation fell back to OpenAI JSON judge: %s", exc)
        return None


def evaluate_factual_and_grounded(
    records: list[dict[str, Any]],
    use_judge: bool = True,
    api_key: str | None = None,
    base_url: str | None = None,
    judge_model: str | None = None,
) -> RagasResult:
    """Score factual correctness and groundedness on answerable records.

    1. When `use_judge=False` (offline CI / unit tests), returns `None` scores cleanly.
    2. Prefers native Ragas (`Faithfulness` + `FactualCorrectness`) when langchain-openai is available.
    3. Falls back to a structured OpenAI-compatible JSON judge against Inferway (zero extra deps).
    """
    if not use_judge:
        return RagasResult(None, None, {}, 0, 0, 0, "disabled")

    key = api_key or os.getenv("INFERWAY_API_KEY") or os.getenv("OPENAI_API_KEY")
    url = base_url or os.getenv("INFERWAY_BASE_URL", "https://api.inferway.ai/v1")
    model = judge_model or os.getenv("INFERWAY_JUDGE_MODEL") or os.getenv("INFERWAY_MODEL")
    if not key or not model:
        return RagasResult(None, None, {}, 0, 0, 0, "unconfigured")

    ragas_out = _evaluate_with_ragas_library(records, key, url, model)
    if ragas_out is not None:
        return ragas_out

    client = OpenAI(base_url=url, api_key=key)
    per_sample: dict[str, dict[str, float | None]] = {}
    fact_vals: list[float] = []
    ground_vals: list[float] = []
    errors = 0
    p_toks = 0
    c_toks = 0

    for rec in records:
        if not rec["answerable"] or not rec["reference_answer"]:
            continue
        prompt = (
            "Grade the Candidate Answer strictly on two 0.0-1.0 metrics:\n"
            "1. factual_correctness: does it match all key facts in Reference Answer?\n"
            "2. groundedness: is every claim strictly supported by Context (no outside hallucination)?\n\n"
            f"Question: {rec['question']}\n"
            f"Context:\n{rec['context']}\n\n"
            f"Reference Answer: {rec['reference_answer']}\n"
            f"Candidate Answer: {rec['answer']}\n\n"
            'Respond ONLY with JSON: {"factual_correctness": 0.0, "groundedness": 0.0}'
        )
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            usage = getattr(resp, "usage", None)
            if usage:
                p_toks += int(getattr(usage, "prompt_tokens", 0) or 0)
                c_toks += int(getattr(usage, "completion_tokens", 0) or 0)
            parsed = _extract_json_object(resp.choices[0].message.content or "")
            f_score = _clamp_score(parsed["factual_correctness"])
            g_score = _clamp_score(parsed["groundedness"])
            fact_vals.append(f_score)
            ground_vals.append(g_score)
            per_sample[rec["id"]] = {
                "factual_correctness": f_score,
                "groundedness": g_score,
            }
        except (KeyError, ValueError, OSError, OpenAIError) as exc:
            logger.warning("Judge failed for sample %s: %s", rec["id"], exc)
            errors += 1
            per_sample[rec["id"]] = {
                "factual_correctness": None,
                "groundedness": None,
            }

    return RagasResult(
        factual_correctness_mean=round(sum(fact_vals) / len(fact_vals), 4) if fact_vals else None,
        groundedness_mean=round(sum(ground_vals) / len(ground_vals), 4) if ground_vals else None,
        per_sample=per_sample,
        judge_error_count=errors,
        prompt_tokens=p_toks,
        completion_tokens=c_toks,
        backend="openai_json_judge",
    )
