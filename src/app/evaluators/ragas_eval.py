"""LLM judge wrapper supporting native Ragas (when compatible) or structured OpenAI JSON judge.

Never hides which backend actually ran: always logs and returns `backend`, token usage,
and explicit `judge_error_count` so failures are never silently scored as 0.0.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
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


def _call_with_retry(
    client: OpenAI,
    model: str,
    prompt: str,
    max_retries: int = 5,
    base_delay: float = 1.5,
) -> tuple[str, int, int]:
    last_exc: Exception | None = None
    use_json_mode = True
    for attempt in range(max_retries):
        try:
            kwargs: dict[str, Any] = {
                "model": model,
                "temperature": 0.0,
                "max_tokens": 1024,
                "messages": [{"role": "user", "content": prompt}],
            }
            if use_json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            resp = client.chat.completions.create(**kwargs)
            content = resp.choices[0].message.content or ""
            usage = getattr(resp, "usage", None)
            p_toks = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
            c_toks = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
            return content, p_toks, c_toks
        except OpenAIError as exc:
            msg = str(exc).lower()
            # Some providers/models reject response_format=json_object with 400; retry without it
            if use_json_mode and ("response_format" in msg or "json_object" in msg or "400" in msg):
                use_json_mode = False
                continue
            last_exc = exc
            if attempt + 1 < max_retries:
                # Longer backoff on HTTP 429 so free-tier RPM windows (e.g. Gemini 15 RPM) reset
                is_rate_limit = "429" in msg or "rate_limit" in msg or "quota" in msg
                wait_s = min(35.0, (6.0 if is_rate_limit else base_delay) * (2**attempt))
                time.sleep(wait_s)
    raise last_exc or RuntimeError("Judge call failed after retries")


def _evaluate_with_ragas_library(
    records: list[dict[str, Any]],
    api_key: str,
    base_url: str,
    judge_model: str,
) -> tuple[RagasResult | None, str | None]:
    """Attempt native Ragas scoring; returns (result, error_reason) loudly."""
    try:
        from langchain_openai import ChatOpenAI  # type: ignore[import-not-found]
        from ragas import EvaluationDataset, SingleTurnSample, evaluate  # type: ignore[import-not-found]
        from ragas.llms import LangchainLLMWrapper  # type: ignore[import-not-found]
        from ragas.metrics import FactualCorrectness, Faithfulness  # type: ignore[import-not-found]
    except ImportError as exc:
        reason = f"native ragas unavailable ({exc}); using openai_json_judge"
        logger.warning(reason)
        return None, reason

    try:
        llm = LangchainLLMWrapper(
            ChatOpenAI(model=judge_model, api_key=api_key, base_url=base_url, temperature=0.0)
        )
        ans_records = [
            r for r in records if r["answerable"] and r["reference_answer"] and not r.get("is_empty")
        ]
        if not ans_records:
            return RagasResult(None, None, {}, 0, 0, 0, "ragas"), None

        samples = [
            SingleTurnSample(
                user_input=r["question"],
                response=r["answer"],
                retrieved_contexts=[c["text"] for c in r.get("retrieved_chunks", [])] or [r["context"]],
                reference=r["reference_answer"],
            )
            for r in ans_records
        ]
        ds = EvaluationDataset(samples=samples)
        result = evaluate(dataset=ds, metrics=[Faithfulness(), FactualCorrectness()], llm=llm)
        df = result.to_pandas()
        per_sample: dict[str, dict[str, float | None]] = {}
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
            per_sample[rec["id"]] = {"groundedness": f_num, "factual_correctness": c_num}

        return (
            RagasResult(
                factual_correctness_mean=round(sum(fact_vals) / len(fact_vals), 4)
                if fact_vals
                else None,
                groundedness_mean=round(sum(faith_vals) / len(faith_vals), 4)
                if faith_vals
                else None,
                per_sample=per_sample,
                judge_error_count=errors,
                prompt_tokens=0,
                completion_tokens=0,
                backend="ragas",
            ),
            None,
        )
    except (OSError, ValueError, RuntimeError, OpenAIError) as exc:
        reason = f"native ragas runtime failed ({exc}); using openai_json_judge"
        logger.warning(reason)
        return None, reason


def score_groundedness_single(
    question: str,
    context: str,
    answer: str,
    api_key: str | None = None,
    base_url: str | None = None,
    judge_model: str | None = None,
) -> tuple[float | None, str, str | None, int, int]:
    """Single-turn groundedness check for live POST /infer playground."""
    if not (answer or "").strip():
        return 0.0, "empty_response", None, 0, 0
    key = api_key or os.getenv("INFERWAY_API_KEY") or os.getenv("OPENAI_API_KEY")
    url = base_url or os.getenv("INFERWAY_BASE_URL", "https://api.inferway.ai/v1")
    model = judge_model or os.getenv("INFERWAY_JUDGE_MODEL") or os.getenv("INFERWAY_MODEL")
    if not key or not model:
        return None, "unconfigured", "INFERWAY_API_KEY or INFERWAY_JUDGE_MODEL not set", 0, 0

    client = OpenAI(base_url=url, api_key=key, timeout=45.0)
    prompt = (
        "Score whether every factual claim in the Candidate Answer is strictly supported "
        "by the Context (0.0 = unsupported/hallucinated, 1.0 = fully grounded).\n\n"
        f"Question: {question}\n"
        f"Context:\n{context}\n\n"
        f"Candidate Answer: {answer}\n\n"
        'Respond ONLY with JSON: {"groundedness": 0.0}'
    )
    try:
        raw, p_toks, c_toks = _call_with_retry(client, model, prompt)
        parsed = _extract_json_object(raw)
        return _clamp_score(parsed["groundedness"]), "openai_json_judge", None, p_toks, c_toks
    except (KeyError, ValueError, OSError, OpenAIError, RuntimeError) as exc:
        return None, "openai_json_judge", str(exc), 0, 0


def evaluate_factual_and_grounded(
    records: list[dict[str, Any]],
    use_judge: bool = True,
    api_key: str | None = None,
    base_url: str | None = None,
    judge_model: str | None = None,
    backend_preference: str = "auto",
    client: OpenAI | None = None,
    on_progress: Any | None = None,
) -> RagasResult:
    """Score factual correctness and groundedness on answerable records.

    - `backend_preference="auto"`: tries native Ragas, falls back loudly to `openai_json_judge`.
    - `backend_preference="openai_json_judge"`: skips Ragas import and calls Inferway directly.
    - `backend_preference="ragas"`: raises RuntimeError if native Ragas cannot run.
    - Empty/truncated answers are scored `None` here (tracked via `empty_response_rate`).
    """
    if not use_judge:
        return RagasResult(None, None, {}, 0, 0, 0, "disabled")

    key = api_key or os.getenv("INFERWAY_API_KEY") or os.getenv("OPENAI_API_KEY")
    url = base_url or os.getenv("INFERWAY_BASE_URL", "https://api.inferway.ai/v1")
    model = judge_model or os.getenv("INFERWAY_JUDGE_MODEL") or os.getenv("INFERWAY_MODEL")
    if client is None and (not key or not model):
        return RagasResult(None, None, {}, 0, 0, 0, "unconfigured")

    if client is None and backend_preference in {"auto", "ragas"}:
        ragas_out, err = _evaluate_with_ragas_library(records, key or "", url, model or "")
        if ragas_out is not None:
            return ragas_out
        if backend_preference == "ragas":
            raise RuntimeError(err or "Native Ragas failed")

    active_client = client or OpenAI(base_url=url, api_key=key, timeout=60.0)
    per_sample: dict[str, dict[str, float | None]] = {}
    fact_vals: list[float] = []
    ground_vals: list[float] = []
    errors = 0
    p_toks = 0
    c_toks = 0

    judge_delay_s = 2.0 if "gemini" in (model or "").lower() else 0.0
    ans_total = sum(1 for r in records if r["answerable"] and r["reference_answer"] and not r.get("is_empty"))
    ans_done = 0
    for rec in records:
        if not rec["answerable"] or not rec["reference_answer"]:
            continue
        if rec.get("is_empty"):
            per_sample[rec["id"]] = {"factual_correctness": None, "groundedness": None}
            continue
        if ans_done > 0 and judge_delay_s > 0:
            time.sleep(judge_delay_s)
        ans_done += 1
        if on_progress:
            on_progress(ans_done, ans_total, f"Judging {rec['id']} ({ans_done}/{ans_total})")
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
            raw, pt, ct = _call_with_retry(active_client, model or "judge", prompt)
            p_toks += pt
            c_toks += ct
            parsed = _extract_json_object(raw)
            f_score = _clamp_score(parsed["factual_correctness"])
            g_score = _clamp_score(parsed["groundedness"])
            fact_vals.append(f_score)
            ground_vals.append(g_score)
            per_sample[rec["id"]] = {"factual_correctness": f_score, "groundedness": g_score}
        except (KeyError, ValueError, OSError, OpenAIError, RuntimeError) as exc:
            logger.warning("Judge failed for sample %s: %s", rec["id"], exc)
            errors += 1
            per_sample[rec["id"]] = {"factual_correctness": None, "groundedness": None}

    return RagasResult(
        factual_correctness_mean=round(sum(fact_vals) / len(fact_vals), 4) if fact_vals else None,
        groundedness_mean=round(sum(ground_vals) / len(ground_vals), 4) if ground_vals else None,
        per_sample=per_sample,
        judge_error_count=errors,
        prompt_tokens=p_toks,
        completion_tokens=c_toks,
        backend="openai_json_judge",
    )
