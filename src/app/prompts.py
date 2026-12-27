"""Shared prompt templates used by live inference (/infer) and kept aligned with tasks/*.yaml."""

from __future__ import annotations

PROMPT_TEMPLATES: dict[str, str] = {
    "v1": (
        "You are a technical API documentation assistant.\n"
        "Answer ONLY using the Context below. Cite sources inline as [doc_id#sec].\n"
        'If the Context does not contain the answer, respond exactly: '
        '"I cannot answer this based on the provided documentation."\n\n'
        "Context:\n{context}\n\n"
        "Question: {question}\n"
        "Answer:"
    ),
    "v2": (
        "You are a strict, citation-first API documentation assistant.\n"
        "Rules:\n"
        "1. Use ONLY facts explicitly stated in the Context. Do not guess or extrapolate.\n"
        "2. Keep the answer concise (1-2 sentences) and attach an exact inline citation "
        "[doc_id#sec] after each claim.\n"
        "3. Never invent a citation ID that does not appear in the Context headers.\n"
        "4. If the Context does not answer the question, output exactly: "
        '"I cannot answer this based on the provided documentation."\n\n'
        "Context:\n{context}\n\n"
        "Question: {question}\n"
        "Answer:"
    ),
}


def render_prompt(version: str, context: str, question: str) -> str:
    template = PROMPT_TEMPLATES.get(version)
    if template is None:
        raise ValueError(f"Unknown prompt version: {version!r}. Expected one of {sorted(PROMPT_TEMPLATES)}.")
    return template.format(context=context, question=question)
