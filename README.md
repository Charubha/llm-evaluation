# LLM Evaluation & Regression Framework

Minimal local evaluation and regression framework built on **[EleutherAI/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)**, **Inferway API**, **FastAPI**, **Prometheus**, and **GitHub Actions** — no Docker or vector database server required.

- **Static Dashboard (GitHub Pages):** `https://charubha.github.io/llm-evaluation/` *(enable **Settings → Pages → Source: GitHub Actions** once pushed)*
- **Architecture Diagram:** [architecture.png](architecture.png)
- **Local Live Playground:** `http://localhost:8000/playground` *(test RAG prompts v1 vs v2 side-by-side with real latency, tokens, citations & refusal detection)*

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
| Avg total tokens *(judge)* | `357.1` | **`319.2`** | `-37.9` |

### Root Cause Caught & Fixed in v0.2.0
Inspecting `results/candidate/scores.json` revealed why `prompt_v2` showed a `-0.061` groundedness drop and `3/22` false refusals:
- All **3 false refusals** (`q-002`, `q-012`, `q-014`) were actually **empty strings (`""`)** from a reasoning/thinking token cutoff — *not* semantic refusals (`q-002` was also `""` in baseline).
- Across the other **19/19 non-empty answerable questions**, `prompt_v2` achieved **`1.000` groundedness**, **`1.000` citation validity**, **0 hallucinated citations**, and **`0.995` factual correctness**, while refusing **`8/8` (`1.000`) unanswerable questions**.
- **Fixes shipped in v0.2.0**:
  - Separated `empty_response_rate` / `empty_response_count` from semantic `false_refusal_rate`.
  - Made `comparator.py` **fail-closed** when required judge metrics are missing (unless `--allow-missing-judge` is passed).
  - Split `avg_retrieval_latency_ms` (BM25) from `avg_latency_ms` (actual LLM HTTP time — stays `n/a` when harness doesn't log it).
  - Made `judge_backend` explicit (`openai_json_judge` by default with retry; native Ragas isolated under optional `.[ragas]` extra with compatible `langchain-community<0.4`).
  - Hardened FastAPI (`_safe_resolve` blocks `../` path traversal, `sys.executable -m lm_eval`, SQLite job persistence in `.cache/jobs.db`, single-run lock, idempotent `POST /compare/gate` counter).
  - Escaped all dynamic HTML in `/dashboard`, added trend SVG, baseline deltas, per-sample failure explorer, and added live `POST /infer` + `GET /playground` UI.

## Quickstart (Windows PowerShell)

```powershell
cd C:\Users\charu\llm-evaluation

Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1

pip install -e ".[dev]"
```

*(Optional native Ragas extra: `pip install -e ".[ragas]"`. Default `openai_json_judge` works out of the box with zero LangChain conflicts.)*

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

### 3. Run Full 30-Item Evaluation & Fail-Closed Gate

```powershell
lm-eval run --config configs/job_baseline.yaml
python -m app.scorer --run-dir results/baseline --config-name baseline_v1_full --task api_docs_v1_prompt_v1 --model qwen/qwen4-35b-a3b-uncensored
Copy-Item results\baseline\scores.json baselines\main.json

lm-eval run --config configs/job_candidate.yaml
python -m app.scorer --run-dir results/candidate --config-name candidate_v2_full --task api_docs_v1_prompt_v2 --model qwen/qwen4-35b-a3b-uncensored
python -m app.comparator --baseline baselines/main.json --candidate results/candidate/scores.json
```

### 4. Start Local Server (`/playground`, `/dashboard`, `/metrics`)

```powershell
uvicorn app.api:app --reload --port 8000
```

- **Live Inference Playground:** `http://localhost:8000/playground`
- **Dashboard (with trends & failure explorer):** `http://localhost:8000/dashboard`
- **Prometheus Metrics:** `http://localhost:8000/metrics` *(optional scrape config in `monitoring/prometheus.yml`)*
- **Swagger API Docs:** `http://localhost:8000/docs`

### 5. Export Snapshot for GitHub Pages

```powershell
python scripts/export_pages.py
```

Commit `docs/` and push to `main` (`.github/workflows/pages.yml` deploys automatically once **Settings → Pages → Source** is set to **GitHub Actions**).

### 6. CI Workflows

- [`.github/workflows/eval-gate.yml`](.github/workflows/eval-gate.yml): `ruff` + `pytest` always; with `INFERWAY_API_KEY` secret runs smoke eval on PR/push/manual (`workflow_dispatch`) and full 30-item eval nightly (`cron`), cancels stale runs (`concurrency`), uploads report artifacts, enforces the **fail-closed** gate, and upserts one PR comment.
- [`.github/workflows/pages.yml`](.github/workflows/pages.yml): publishes `docs/` to GitHub Pages.
