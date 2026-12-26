# LLM Evaluation & Regression Framework

Minimal local evaluation and regression framework built on **[EleutherAI/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)**, **Inferway API**, **Ragas**, **FastAPI**, **Prometheus**, and **GitHub Actions** — no Docker or vector database server required.

![Architecture](architecture.png)

## Live Local Dashboard

![Dashboard](dashboard.png)

## Real Benchmark & Regression Case Study (30 Samples)

Evaluated `qwen/qwen4-35b-a3b-uncensored` on `datasets/api_docs_v1/enriched_bm25_k3.jsonl` (**22 answerable + 8 unanswerable**, pure-Python BM25 `top_k=3`, **100% retrieval recall@3**):

| Metric | `baseline_v1_full` (`prompt_v1`) | `candidate_v2_full` (`prompt_v2`) | Delta |
|---|---:|---:|---:|
| Factual correctness | `0.818` | **`0.859`** | `+0.041` |
| Groundedness (Faithfulness) | **`0.925`** | `0.864` | **`-0.061`** (gate caught) |
| Citation precision | `0.750` | **`0.841`** | `+0.091` |
| Refusal recall (8 unanswerable) | **`1.000`** | **`1.000`** | `0.000` |
| False refusal rate (22 answerable) | **`0.045`** (`1/22`) | `0.136` (`3/22`) | **`+0.091`** |
| Hallucinated citation rate | **`0.000`** | **`0.000`** | `0.000` |
| Avg total tokens | `357.1` | **`319.2`** | `-37.9` |

### Root Cause Analysis of the Caught Regression
Inspecting `results/candidate/scores.json` revealed why `prompt_v2` showed a `-0.061` groundedness drop and `3/22` false refusals:
- All **3 false refusals** (`q-002`, `q-012`, `q-014`) returned **empty strings (`""`)** instead of real refusals (`q-002` also returned `""` in baseline). This happens when a reasoning/thinking model exhausts its output token budget before emitting the final message content (or returns `None` to `lm-eval`).
- Across the remaining **19/19 non-empty answerable questions**, `prompt_v2` achieved **`1.000` groundedness**, **`1.000` citation validity**, **zero hallucinated IDs**, and **`0.995` factual correctness** (18× `1.0`, 1× `0.9`), while refusing **`8/8` unanswerable questions (`1.000`)**.
- **Takeaway**: Empty/truncated model responses should always be audited separately from semantic refusals — treating `""` as a refusal masked a generation-cutoff issue inside refusal and groundedness metrics.

## Quickstart (Windows PowerShell)

```powershell
cd C:\Users\charu\llm-evaluation

# Allow venv activation for this PowerShell window & activate
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1

pip install -e ".[dev]"
```

*(Uses Python `3.13` locally; if you create a fresh venv on another machine, use `py -3.12` or `py -3.13`.)*

### 1. Configure Inferway API Key

```powershell
Copy-Item .env.example .env
# Edit .env with your Inferway key and model ID (never commit .env!)

$env:OPENAI_API_KEY = "inferway_live_YOUR_KEY"
$env:INFERWAY_API_KEY = $env:OPENAI_API_KEY
$env:INFERWAY_BASE_URL = "https://api.inferway.ai/v1"
```

### 2. Build RAG-Enriched Datasets & Manifest

```powershell
python -m app.rag_prep --method bm25 --top-k 3 --smoke-out datasets/api_docs_v1/dev_smoke.jsonl --write-manifest
```

### 3. Run Full 30-Item Evaluation & Quality Gate

```powershell
# Baseline (prompt_v1)
lm-eval run --config configs/job_baseline.yaml
python -m app.scorer --run-dir results/baseline --config-name baseline_v1_full --task api_docs_v1_prompt_v1 --model qwen/qwen4-35b-a3b-uncensored
Copy-Item results\baseline\scores.json baselines\main.json

# Candidate (prompt_v2) + regression gate
lm-eval run --config configs/job_candidate.yaml
python -m app.scorer --run-dir results/candidate --config-name candidate_v2_full --task api_docs_v1_prompt_v2 --model qwen/qwen4-35b-a3b-uncensored
python -m app.comparator --baseline baselines/main.json --candidate results/candidate/scores.json
```

### 4. Local Dashboard & Prometheus `/metrics`

```powershell
uvicorn app.api:app --reload --port 8000
```

- Dashboard: `http://localhost:8000/dashboard`
- Prometheus metrics: `http://localhost:8000/metrics` *(optional scrape config in `monitoring/prometheus.yml`)*
- API docs: `http://localhost:8000/docs`

### 5. GitHub Actions CI Quality Gate

`.github/workflows/eval-gate.yml` runs:
- **Always**: `ruff check src tests` + offline `pytest -v`.
- **When `INFERWAY_API_KEY` secret is configured**: fast PR smoke evaluation (`configs/job_pr_smoke.yaml` — 7 answerable + 3 unanswerable items from `dev_smoke.jsonl`), compares against `baselines/main.json`, posts a Markdown diff comment on the PR, and fails on regression.
