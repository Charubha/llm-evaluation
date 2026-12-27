"""Multi-provider OpenAI-compatible registry for BYOK evaluation & benchmarking."""

from __future__ import annotations

import os
from dataclasses import dataclass
from urllib.parse import urlparse


@dataclass(frozen=True)
class ProviderSpec:
    id: str
    label: str
    base_url: str
    env_key: str | None
    default_model: str
    requires_key: bool
    placeholder_key: str
    notes: str


PROVIDERS: dict[str, ProviderSpec] = {
    "inferway": ProviderSpec(
        id="inferway",
        label="Inferway",
        base_url="https://api.inferway.ai/v1",
        env_key="INFERWAY_API_KEY",
        default_model="qwen/qwen4-35b-a3b-uncensored",
        requires_key=True,
        placeholder_key="inferway_live_...",
        notes="Free tier open-weight models (OpenAI-compatible).",
    ),
    "gemini": ProviderSpec(
        id="gemini",
        label="Google Gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        env_key="GEMINI_API_KEY",
        default_model="gemini-3.1-flash-lite",
        requires_key=True,
        placeholder_key="AIza...",
        notes="Google AI Studio OpenAI-compatible endpoint (free tier: flash-lite).",
    ),
    "groq": ProviderSpec(
        id="groq",
        label="Groq",
        base_url="https://api.groq.com/openai/v1",
        env_key="GROQ_API_KEY",
        default_model="openai/gpt-oss-20b",
        requires_key=True,
        placeholder_key="gsk_...",
        notes="Ultra-fast inference (no logprobs; generate_until ready).",
    ),
    "openai": ProviderSpec(
        id="openai",
        label="OpenAI",
        base_url="https://api.openai.com/v1",
        env_key="OPENAI_API_KEY",
        default_model="gpt-4o-mini",
        requires_key=True,
        placeholder_key="sk-...",
        notes="Standard OpenAI chat completions endpoint.",
    ),
    "openrouter": ProviderSpec(
        id="openrouter",
        label="OpenRouter",
        base_url="https://openrouter.ai/api/v1",
        env_key="OPENROUTER_API_KEY",
        default_model="meta-llama/llama-3.3-70b-instruct:free",
        requires_key=True,
        placeholder_key="sk-or-...",
        notes="Unified gateway to 100+ commercial & open-weight models.",
    ),
    "ollama": ProviderSpec(
        id="ollama",
        label="Ollama (Local)",
        base_url="http://localhost:11434/v1",
        env_key=None,
        default_model="llama3.2",
        requires_key=False,
        placeholder_key="(no key needed)",
        notes="Runs fully offline against a local Ollama server.",
    ),
    "custom": ProviderSpec(
        id="custom",
        label="Custom OpenAI-Compatible",
        base_url="",
        env_key=None,
        default_model="",
        requires_key=False,
        placeholder_key="Bearer token (optional)",
        notes="vLLM, LM Studio, Together, Fireworks, DeepSeek, etc.",
    ),
}


def validate_base_url(url: str) -> str:
    cleaned = (url or "").strip()
    if not cleaned:
        raise ValueError("base_url is required for custom provider")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Invalid base_url (must be http/https): {cleaned!r}")
    return cleaned


def resolve_provider(
    provider_id: str,
    api_key: str | None = None,
    base_url: str | None = None,
) -> tuple[str, str, str]:
    """Return (provider_id, effective_base_url, effective_api_key) without logging secrets."""
    pid = (provider_id or "inferway").strip().lower()
    spec = PROVIDERS.get(pid)
    if spec is None:
        raise ValueError(f"Unknown provider: {provider_id!r}. Valid: {sorted(PROVIDERS)}")

    effective_url = validate_base_url(base_url) if base_url else (
        os.getenv("INFERWAY_BASE_URL", spec.base_url) if pid == "inferway" else spec.base_url
    )
    if not effective_url:
        raise ValueError(f"Provider '{pid}' requires an explicit base_url")

    provided_key = (api_key or "").strip()
    env_key = ""
    if spec.env_key:
        env_key = (os.getenv(spec.env_key) or "").strip()
    if not env_key and pid == "inferway":
        env_key = (os.getenv("OPENAI_API_KEY") or "").strip()

    effective_key = provided_key or env_key
    if spec.requires_key and not effective_key:
        raise ValueError(
            f"No API key provided for {spec.label}. Enter your key in the UI or set {spec.env_key}."
        )
    if not spec.requires_key and not effective_key:
        effective_key = "not-needed"

    return pid, effective_url, effective_key


def list_providers_public() -> list[dict]:
    """Return non-sensitive provider metadata including whether server .env has a key."""
    items: list[dict] = []
    for spec in PROVIDERS.values():
        has_env = False
        if spec.env_key:
            has_env = bool((os.getenv(spec.env_key) or "").strip())
        if not has_env and spec.id == "inferway":
            has_env = bool((os.getenv("OPENAI_API_KEY") or "").strip())
        items.append(
            {
                "id": spec.id,
                "label": spec.label,
                "base_url": spec.base_url,
                "env_key": spec.env_key,
                "default_model": spec.default_model,
                "requires_key": spec.requires_key,
                "placeholder_key": spec.placeholder_key,
                "notes": spec.notes,
                "server_key_configured": has_env,
            }
        )
    return items
