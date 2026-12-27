<div align="center">

# LLM Eval Studio

**Enterprise-Grade Multi-Provider BYOK Evaluation, Benchmarking & Regression Framework**

[![CI Quality Gate](https://github.com/Charubha/llm-evaluation/actions/workflows/eval-gate.yml/badge.svg)](https://github.com/Charubha/llm-evaluation/actions/workflows/eval-gate.yml)
[![GitHub Pages](https://img.shields.io/badge/Dashboard-GitHub%20Pages-4f46e5?logo=github)](https://charubha.github.io/llm-evaluation/)
[![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Prometheus](https://img.shields.io/badge/Prometheus-Metrics-E6522C?logo=prometheus&logoColor=white)](https://prometheus.io/)
[![lm-eval](https://img.shields.io/badge/EleutherAI-lm--eval--harness-6D28D9)](https://github.com/EleutherAI/lm-evaluation-harness)

**Supported Providers (BYOK):**
![Gemini](https://img.shields.io/badge/Google%20Gemini-4285F4?logo=googlegemini&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-F55036)
![Inferway](https://img.shields.io/badge/Inferway%20Qwen4-6D28D9)
![OpenAI](https://img.shields.io/badge/OpenAI-0D9488?logo=openai&logoColor=white)
![OpenRouter](https://img.shields.io/badge/OpenRouter-2563EB)
![Ollama](https://img.shields.io/badge/Ollama%20Local-334155)

[**Live Leaderboard →**](https://charubha.github.io/llm-evaluation/) · [**Architecture**](architecture.png) · [**API Docs (`/docs`)**](#quick-start)

</div>

---

## Architecture

![Architecture](architecture.png)

## Live Cross-Provider CI Benchmark Leaderboard (Neutral Judge)

Verified live in **GitHub Actions** on `datasets/api_docs_v1/dev_smoke.jsonl` (**7 answerable + 3 unanswerable**, pure-Python BM25 `top_k=3`, **`100%` recall@3**), graded by **one neutral judge (`gemini:gemini-3.1-flash-lite`)** with **0 judge errors across all 30 evaluations**:

| Provider & Model | Factual | Grounded | Cit. Prec. | Refusal Recall | False Ref. | Empty | p95 Latency | SLA Budget | Avg Tokens | Judge Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Groq** · `openai/gpt-oss-20b` | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **`0.000`** | **`0.000`** | **`337 ms`** | `≤ 2 s` | `652` | `0` |
| **Google Gemini** · `gemini-3.1-flash-lite` | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **`0.000`** | **`0.000`** | `2,238 ms` | `≤ 6 s` | **`507`** | `0` |
| **Inferway** · `qwen/qwen4-35b-a3b-uncensored` | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **`0.000`** | **`0.000`** | `39,684 ms` | `≤ 45 s` | `555` | `0` |

> **Key engineering wins:**
> - **Groq** was **118× faster** than Inferway (`337 ms` vs `39,684 ms` p95) at identical `1.000` quality.
> - **Gemini Flash-Lite** delivered the best **token efficiency** (`507 tokens` avg, `2.2 s` p95).
> - **Real SLA catch:** Our fail-closed CI gate initially exited `1` (`FAIL`) when Inferway (`39.7 s`) breached the global `15 s` ceiling — prompting **tiered per-provider SLA ceilings** in `configs/thresholds.yaml` instead of weakening the fast-tier SLA for Groq and Gemini.

## Local Analytics Dashboard

![Dashboard](dashboard.png)

## 30-Item Regression Case Study (`prompt_v1` vs `prompt_v2`)

| Metric | `baseline_v1_full` (`prompt_v1`) | `candidate_v2_full` (`prompt_v2`) | Delta |
|---|---:|---:|---:|
| Factual correctness | `0.818` | **`0.859`** | `+0.041` |
| Groundedness | **`0.925`** | `0.864` | **`-0.061`** *(caught)* |
| Citation precision | `0.750` | **`0.841`** | `+0.091` |
| Refusal recall (8 unanswerable) | **`1.000`** | **`1.000`** | `0.000` |
| False refusal rate (22 answerable) | **`0.045`** | `0.136` | `+0.091` |
| Hallucinated citation rate | **`0.000`** | **`0.000`** | `0.000` |

**Root cause uncovered:** All 3 false refusals (`q-002`, `q-012`, `q-014`) were **empty strings (`""`)** from reasoning-token cutoffs — *not* semantic refusals. Across the remaining **19/19 non-empty answers**, `prompt_v2` achieved **`1.000` groundedness**, **`1.000` citation validity**, and **`0.995` factual correctness**.

## Production Engineering Highlights

- **Privacy-first BYOK Vault**: Browser keys stay strictly in `sessionStorage`, sent in memory per request, **never** written to disk, SQLite, logs, or `scores.json` *(covered by unit test)*.
- **Honest Telemetry**: Splits BM25 `avg_retrieval_latency_ms` from real HTTP `avg_latency_ms`/`p95_latency_ms` and separates candidate vs judge token counts.
- **Empty vs Refusal Separation**: Blank/truncated outputs are tracked explicitly as `empty_response_rate` instead of polluting refusal recall or false refusal rate.
- **Claim-Level Citation Support**: Validates `[doc_id#sec]` existence, precision/recall, hallucinated IDs, **and** lexical token support against cited passage text (`citation_support`).
- **Statistical Helpers**: Wilson 95% and sample-mean 95% confidence intervals in `src/app/stats.py`.
- **Fail-Closed Quality Gate**: `comparator.py` rejects missing required judge metrics, enforces floors, max deltas, `empty_response_rate`, and `judge_error_rate` ceilings.
- **Hardened FastAPI**: Path traversal blocking (`_safe_resolve`), XSS-escaped UIs, SQLite-persisted background jobs with live progress, concurrency lock, idempotent `POST /compare/gate` Prometheus counter.
- **Multi-Provider CI**: `.github/workflows/eval-gate.yml` auto-detects `GROQ_API_KEY`, `INFERWAY_API_KEY`, and `GEMINI_API_KEY` secrets, picks a neutral judge, runs smoke evals on PRs + full 30-item nightly cron, uploads artifacts, and upserts one clean PR comparison comment.
- **Optional Full Observability Stack**: `docker-compose.yml` launches `api` + **Prometheus** (`:9090`) + **Grafana** (`:3000`) in one command.

## Quick Start

### Option A — Local Python (Zero Docker)
```powershell
cd C:\Users\charu\llm-evaluation
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Optional: configure server-side keys in .env (or paste keys in the browser UI)
Copy-Item .env.example .env

# Start unified BYOK Studio (without --reload during long benchmarks)
uvicorn app.api:app --port 8000
```
Open:
- **BYOK Studio:** `http://localhost:8000/platform`
- **Enterprise Dashboard & Leaderboard:** `http://localhost:8000/dashboard`
- **Side-by-Side Playground:** `http://localhost:8000/playground`
- **Prometheus Metrics:** `http://localhost:8000/metrics`
- **OpenAPI Docs:** `http://localhost:8000/docs`

### Option B — Full Enterprise Stack (Docker Compose)
```bash
docker compose up --build
```
- API & Studio: `http://localhost:8000`
- Prometheus: `http://localhost:9090`
- Grafana: `http://localhost:3000` *(default login: `admin` / `admin`)*

### Tests & Export GitHub Pages
```powershell
ruff check src tests scripts
pytest -v
python scripts/export_pages.py
```
