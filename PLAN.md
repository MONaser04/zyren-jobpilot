# ŽYREN JobPilot — Architecture & Execution Reference (`zyren-jobpilot`)

**Language policy:** all code, templates, docs, and generated artifacts support English (`en`) and German (`de`) with deterministic Gate 1 verification.
**Scope:** deterministic job discovery, semantic ranking, contextual eligibility, and template-locked cover-letter generation. Orchestrated by **n8n 2.45.0 + native Python runners**. **No automatic submission — the human always reviews and applies.**
**Status:** implemented architecture & execution reference (open-source / general-purpose edition).

---

## 0. Objective, constraints, non-goals

| # | Item | Type |
|---|---|---|
| C1 | CV is immutable; parsed **once** into human-confirmed `facts.json` | Constraint |
| C2 | Only `cover_letter.docx` is generated (no CV regeneration) | Constraint |
| C3 | Output per job: `cover_letter.docx` + `job.txt` (URL, fetch/open proof) + `gaps.md` (unprovable requirements) | Constraint |
| C4 | No automatic submission; the human applies | Constraint |
| C5 | Modes: `auto` (unattended) and `approval` (pause + human Approve/Reject) | Goal |
| C6 | Durable 24h scheduling surviving container/host restarts | Goal |
| C7 | No text is ever truncated from a job posting (END truncation banned) | Constraint |
| C8 | Fixed models: `nvidia/nemotron-3.5-embed-8b`, `nvidia/nemotron-3.5-rerank-8b`. All LLM models user-selected | Constraint |
| C9 | Artifacts English-only | Constraint |
| X1 | Not in scope: sending emails, browser auto-apply, LinkedIn automation | Non-goal |
| X2 | Ordered per-role fallback chains supported for `analyzer` and `drafter` (`minimaxai/minimax-m3.1-flash` <-> `mistralai/mistral-large-4-1t-a52b` -> `nvidia/nemotron-3.5-super-vl-120b-a12b`); `critic` fixed on `nvidia/nemotron-3.5-super-vl-120b-a12b` | Architecture (v4.3 update) |

---

## 1. Architecture (3 layers, 2 containers)

```mermaid
flowchart LR
    subgraph L1["Layer 1 — n8n 2.45.0 (n8nio/n8n) — orchestration only"]
        SCHED["Schedule Trigger<br/>(Durable Scheduler)"] --> CODE["Python Code Nodes<br/>(run in runners container)"]
        CODE --> HITL["Telegram / Gmail<br/>Send and Wait for Approval"]
    end
    subgraph L2["Layer 2 — n8nio/runners 2.45.0 — task execution"]
        RUNNER["Python task runner<br/>scripts + modules"]
    end
    subgraph L3["Layer 3 — storage"]
        NV[("Named Volume (Linux FS)<br/>jobs_ledger.sqlite — WAL")]
        WS[("Bind Mount → Host Workspace<br/>./ (config/ template/ data/ out/ scripts/)")]
    end
    CODE --> RUNNER
    RUNNER --> NV
    RUNNER --> WS
    HITL --> CODE
```

**Execution path = B (mandatory, documented):** all Python runs as **Code Nodes inside `n8nio/runners`**, and the **SQLite named volume is mounted directly into the runners container**. The n8n main container keeps the v2 default (`Execute Command` disabled, no `NODES_EXCLUDE=[]`) — no security downgrade.

---

## 2. Project structure

```text
zyren-jobpilot/
├── PLAN.md                          ← architecture & execution reference
├── README.md                        ← full setup, usage, and customization guide
├── .env.example                     ← environment variable template (copy to .env)
├── .gitignore                       ← excludes .env, private CV/facts, backups, and out/
├── docker-compose.yml               ← n8n 2.45.0 + runners 2.45.0 (path B)
├── Dockerfile.runners               ← extends n8nio/runners with python deps
├── n8n-task-runners.json            ← minimal form: runner-type + env-overrides
├── workflows/
│   ├── daily_job_pipeline.json      ← scheduled + manual pipeline & Gmail HITL
│   ├── live_dashboard.json          ← live HTML status webhook & mode control
│   └── weekly_maintenance.json      ← scheduled retention pruning & SQLite maintenance
├── config/
│   ├── settings.json                ← generic profile, mode, boards & filters config
│   └── models.yaml                  ← role model fallback chains & capabilities
├── template/
│   ├── cover_letter_template.docx   ← clean neutral A4 DOCX template with {{slots}}
│   ├── cover-letter.template.md     ← locked 9-section order + 15 {{placeholders}}
│   └── cover-letter.rules.md        ← drafting rules, tone, anti-cliché constraints
├── data/
│   ├── facts.example.json           ← sanitized sample candidate facts schema
│   ├── cv_source.docx               ← (gitignored) user's immutable CV
│   ├── facts.json                   ← (gitignored) extracted human-confirmed facts
│   └── backup/                      ← (gitignored) SQLite snapshot backups
├── scripts/
│   ├── common/
│   │   ├── decisions.py             ← Google Decisions API client + gate helpers
│   │   ├── envutil.py               ← local .env fallback loader for runner CLI/nodes
│   │   ├── jsonutil.py              ← fence strip + schema validate
│   │   ├── ledger.py                ← SQLite connect, WAL assert, version check, backup
│   │   ├── models.py                ← models.yaml loader, ModelRouter & fallback logic
│   │   ├── ratelimit.py             ← Nvidia/Google rate limiters + AtsLimiter
│   │   ├── textnorm.py              ← \xad strip + whitespace collapse
│   │   └── tokens.py                ← char/token estimation + adaptive calibration
│   ├── extract_facts.py             ← Stage: parse CV DOCX -> candidate facts JSON
│   ├── ingest_jobs.py               ← Stage 0: adapters, liveness, hard pre-filters
│   ├── decision_gate.py             ← Gate 0: Google Decisions semantic screening
│   ├── score_jobs.py                ← Stage 1/2: Nemotron embeddings + BM25 RRF
│   ├── rerank_jobs.py               ← Stage 3/4: Nemotron rerank + tiering
│   ├── eligibility.py               ← Stage 5: full-posting analyzer & negation guard
│   ├── draft_letter.py              ← Stage 6: cited slot drafting
│   ├── check_letter.py              ← Gate 1: deterministic rules & length verifier
│   ├── critic_letter.py             ← Gate 2: cross-family LLM critic + repair loop
│   ├── export_bundle.py             ← DOCX slot render, XML hygiene check, job.txt/gaps.md
│   ├── dashboard_stats.py           ← live HTML dashboard & metrics aggregator
│   ├── maintenance.py               ← retention cleanup, VACUUM & snapshot backup
│   └── run_pipeline.py              ← unified staged CLI + end-to-end orchestrator
├── out/                             ← (gitignored) Tier_A/B/C per-job bundles
├── eval/
│   ├── jobs_20.json                 ← 20 labeled multi-domain calibration jobs
│   ├── eligibility_cases.json       ← negated-requirement & constraint test cases
│   └── run_eval.py                  ← calibration & filter regression runner
└── tests/                           ← unittest suite (pipeline, gates, caching, resilience)
```

---

## 3. Verified constants (each with source, Nov 2026)

| Constant | Value | Source |
|---|---|---|
| `PAIR_LIMIT_TOKENS` | 10240 | NVIDIA OpenAPI `/reranking` (query + passage context) |
| `RERANK_MAX_PASSAGES` | 512 | OpenAPI `RankRequest.maxItems` |
| `PACK_PASSAGES_PER_REQ` | 480 | derived: 512 − estimation margin |
| `EMBED_BATCH` | (32, 64) | defensive vs the **documented** `413 Payload too large`; there is **no documented count cap** on the `input` array |
| `CHUNK_OVERLAP_TOKENS` | 500 | design choice |
| `RERANK_CHARS_PER_TOKEN` | 2.5 | measured **2.955** on the rerank tokenizer (dense German technical text) |
| `EMBED_CHARS_PER_TOKEN` | 2.5 | measured **3.094** on embed-8b on the same text — unified for safety |
| `RERANK_USAGE_MODEL` | `prompt_tokens = N × (query + passage)` | measured: N=1 → **123**, N=3 → **369** |
| `SAFETY_MARGIN_TOKENS` | 256 | design choice |
| `NIM_RPM_BUDGET` | 40 | official build.nvidia.com help-center FAQ |
| `NIM_PACING_SECONDS` | 1.5 + jitter | derived from 40 RPM; per-account, shared across models |
| `SQLITE_MIN_VERSION` | (3, 51, 3) | sqlite.org release log: WAL-reset corruption fix |
| `BUSY_TIMEOUT_MS` | 15000 | explicit (Python sqlite3 default is 5000 ms, measured locally) |
| `THRESHOLD` | relative within batch | rerank logits are unbounded raw values (measured −2.99 … −3.75) |
| `COMPLETION_CAP` | per chosen model | from `models.yaml`, never global |
| `CRITIC_SEPARATION` | critic model must differ from analyzer & drafter | ZyrenClaw spec |

**NIM endpoint map (verified):**

| Purpose | Method + URL |
|---|---|
| Embeddings | `POST https://integrate.api.nvidia.com/v1/embeddings` |
| Reranking | `POST https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-8b/reranking` |
| Chat (any user model) | `POST https://integrate.api.nvidia.com/v1/chat/completions` |

---

## 4. Model policy

```yaml
# config/models.yaml — Role model assignments, ordered fallback chains & per-model capabilities.
llm:
  analyzer:
    chain:
      - "minimaxai/minimax-m3.1-flash"
      - "mistralai/mistral-large-4-1t-a52b"
      - "nvidia/nemotron-3.5-super-vl-120b-a12b"
  drafter:
    chain:
      - "mistralai/mistral-large-4-1t-a52b"
      - "minimaxai/minimax-m3.1-flash"
      - "nvidia/nemotron-3.5-super-vl-120b-a12b"
  critic:
    id: "nvidia/nemotron-3.5-super-vl-120b-a12b"   # Fixed critic model
models:
  "minimaxai/minimax-m3.1-flash":
    context: 0
    completion_cap: 0
    max_tokens: 0
    reasoning: none|low|high
    structured_output: false
    json_schema_strict: false
  "mistralai/mistral-large-4-1t-a52b":
    context: 0
    completion_cap: 0
    max_tokens: 0
    reasoning: none|low|high
    structured_output: false
    json_schema_strict: false
  "nvidia/nemotron-3.5-super-vl-120b-a12b":
    context: 0
    completion_cap: 0
    max_tokens: 0
    reasoning: none|low|high
    structured_output: false
    json_schema_strict: false
retrieval:
  embed: "nvidia/nemotron-3.5-embed-8b"
  rerank: "nvidia/nemotron-3.5-rerank-8b"
```

**Rules:**
- Verify model reachability against `POST https://integrate.api.nvidia.com/v1/chat/completions` (`nvidia/nemotron-3.5-*` may be omitted from `GET /v1/models` while still served by `/v1/chat/completions`).
- Fallback across `llm.analyzer.chain` / `llm.drafter.chain` is triggered **only** on model/server congestion or unavailability (`HTTP 500/502/503/504`, `TimeoutException`/`ConnectError`, `HTTP 404`, or `HTTP 429` persisting after retries) — never on schema/format errors, `finish_reason=length`, Gate 1 draft violations, or `HTTP 401/402/403`.
- On unsupported `response_format` (`HTTP 400/422`), degrade on the **same** active model: `json_schema+strict` → `json_object` → no `response_format` + Python parser (`jsonutil.py`).
- Primary (`chain[0]`) families for `analyzer` and `drafter` must differ from the fixed `critic` family (`nvidia`). If `drafter` degrades to the `critic` family (`same_family_degraded = true`), the job must route to `approval` mode instead of unattended `auto` export.

---

## 5. Infrastructure (path B)

### 5.1 `docker-compose.yml` (conceptual contract — exact YAML in Step 1)

```yaml
services:
  n8n:
    image: docker.n8n.io/n8nio/n8n:2.45.0
    container_name: job-agent-n8n
    restart: unless-stopped
    ports:
      - "127.0.0.1:5678:5678"
    environment:
      - N8N_HOST=localhost
      - N8N_PORT=5678
      - N8N_PROTOCOL=http
      - GENERIC_TIMEZONE=Europe/Berlin
      - TZ=Europe/Berlin
      - N8N_RESTRICT_FILE_ACCESS_TO=/workspace
      - N8N_RUNNERS_MODE=external
      - N8N_RUNNERS_BROKER_LISTEN_ADDRESS=0.0.0.0
      - N8N_RUNNERS_AUTH_TOKEN=<shared-secret>
      - N8N_RUNNERS_TASK_TIMEOUT=600
      - N8N_USE_WORKFLOW_PUBLICATION_SERVICE=true     # required by the durable scheduler
      - EXECUTIONS_DATA_SAVE_ON_ERROR=all
      - EXECUTIONS_DATA_SAVE_ON_SUCCESS=none
      - EXECUTIONS_DATA_PRUNE=true
      - EXECUTIONS_DATA_MAX_AGE=168
    volumes:
      - n8n_data:/home/node/.n8n
      - ./:/workspace

  task-runners:
    build:
      context: .
      dockerfile: Dockerfile.runners
    container_name: job-agent-runners
    restart: unless-stopped
    environment:
      - N8N_RUNNERS_TASK_BROKER_URI=http://n8n:5679
      - N8N_RUNNERS_AUTH_TOKEN=<shared-secret>
      - N8N_RUNNERS_LAUNCHER_LOG_LEVEL=info
      - N8N_RUNNERS_MAX_CONCURRENCY=2
      - N8N_RUNNERS_TASK_TIMEOUT=600
    volumes:
      - ./:/workspace
      - jobpilot_sqlite:/data/sqlite        # live DB: Linux FS inside the VM
    depends_on:
      - n8n

volumes:
  n8n_data:
  jobpilot_sqlite:
```

### 5.2 `Dockerfile.runners` (conceptual contract)

```dockerfile
FROM n8nio/runners:2.45.0                   # versions must match n8n exactly
USER root
RUN cd /opt/runners/task-runner-python && \
    uv pip install \
    python-docx==1.2.0 \
    lxml==6.1.3 \
    httpx==0.28.1 \
    pydantic==2.11.0 \
    pypdf==5.3.0
COPY n8n-task-runners.json /etc/n8n-task-runners.json
USER runner
```

### 5.3 `n8n-task-runners.json` (minimal, documented form)

```json
{
  "task-runners": [
    {
      "runner-type": "javascript",
      "env-overrides": {
        "NODE_FUNCTION_ALLOW_BUILTIN": "*",
        "NODE_FUNCTION_ALLOW_EXTERNAL": "*"
      }
    },
    {
      "runner-type": "python",
      "env-overrides": {
        "N8N_RUNNERS_BUILTINS_DENY": "",
        "N8N_RUNNERS_STDLIB_ALLOW": "*",
        "N8N_RUNNERS_EXTERNAL_ALLOW": "*"
      }
    }
  ]
}
```

> Documented consequences (accepted): the default deny list includes `open`, `eval`, `exec`; empty string disables the deny list. `N8N_BLOCK_RUNNER_ENV_ACCESS` defaults to `true` — scripts read config from files, not environment.

### 5.4 SQLite durability (item 1, adopted)

- **Live DB** `jobs_ledger.sqlite` lives **only** in `jobpilot_sqlite` (Linux FS inside the Docker VM). Never a Windows bind mount for a live WAL DB — SQLite docs: “WAL does not work over a network filesystem” because the wal-index is an mmap’d file beside the database.
- On connect: `PRAGMA journal_mode=WAL`, `PRAGMA busy_timeout=15000`, `PRAGMA synchronous=NORMAL`; **assert** the returned mode is `wal`, else log a warning and fall back to a single-writer queue limiter.
- **Version check (mandatory, numeric):**
  ```python
  if tuple(map(int, sqlite3.sqlite_version.split("."))) < (3, 51, 3):
      raise RuntimeError("SQLite<3.51.3: WAL-reset corruption bug present")
  ```
  (String comparison is prohibited — `"3.9.0" > "3.51.3"` is true lexicographically.)
- After every cycle: `sqlite3.Connection.backup()` → `/workspace/data/backup/jobs_ledger_backup.sqlite` (a plain file written through the bind mount — the 9P layer is never inside the SQLite locking path).

---

## 6. Database schema (`jobs_ledger.sqlite`)

| Table | Purpose | Key columns |
|---|---|---|
| `jobs` | one posting, deduplicated | `id`, `apply_url_key` UNIQUE, `title_key`, `company`, `title`, `description`, `skills`, `posted_at`, `first_seen_at`, `closed_at`, `origin` |
| `job_listings` | where a job was seen | `(source_id, external_id)` UNIQUE, `last_seen_at` |
| `job_chunks` | chunked text + vectors | `(job_id, idx)`, `text`, `vec` (BLOB, 4096 or 1024 dim), `chunk_count` |
| `facts` | one-claim facts | `id` (`FACT-n`), `text`, `confirmed`, `source`, `role_id` |
| `facts_meta` | `facts_version` (monotonic), `facts_blob_hash` | single row |
| `rank_state` | ranking state | `job_id`, `rank_fingerprint`, `score`, `ranked_at`, `first_seen_at`, `rank_attempts` |
| `eligibility` | analyzer verdicts | `job_id`, `verdict`, `quote`, `quote_hash`, `fingerprint`, `updated_at` |
| `api_rate_state` | the 40 RPM limiter | single row: `next_allowed_at` |
| `daily_spend` | quota ledger | `utc_date` PK, `spend_usd`, `llm_calls`, `retrieval_calls` |
| `outputs` | generated artifacts | `job_id`, `kind` (`letter`), `path`, `included`, `body`, `reviewed_at` |
| `output_facts` | citation snapshots | `(output_id, fact_id)`, `fact_text_snapshot` |
| `runs` | cycle log | `id`, `started_at`, `ended_at`, `mode`, `result`, `error` |

---

## 7. Rate limiters (enforced, not advisory)

```python
# scripts/common/ratelimit.py
class NimLimiter:
    """Shared across ALL Python Code nodes and all retries.
    One account → one 40 RPM budget across every NVIDIA model."""
    def acquire(self, conn):              # conn = ledger connection
        while True:
            conn.execute("BEGIN IMMEDIATE")     # single-row write lock
            row = conn.execute("SELECT next_allowed_at FROM api_rate_state").fetchone()
            now = time.time()
            ready = max(now, row["next_allowed_at"])
            conn.execute("UPDATE api_rate_state SET next_allowed_at = ?", (ready + 1.5 + jitter,))
            conn.commit()                        # RELEASE the lock before HTTP
            if ready <= now: return
            time.sleep(ready - now)              # short sleeps only

class AtsLimiter:                                  # Greenhouse/Lever/Ashby etc.
    """Rolecraft politeness: ≤2 concurrent per host, 400–900 ms spacing,
    10 s timeout, 3 retries honoring Retry-After, 2 MB response cap."""
```

Rules: every NIM call in every script passes `NimLimiter` first; native n8n HTTP nodes must never call NVIDIA NIM (they would bypass the limiter); the limiter is never held across the HTTP call.

---

## 8. Pipeline

### STAGE 0 — ingest + liveness (`ingest_jobs.py`, mode `--run`)
1. Sources from `config/settings.json` → boards (Greenhouse/Lever/Ashby/SmartRecruiters endpoints per the verified catalog in §3).
2. Politeness via `AtsLimiter`; skip blocked hosts (LinkedIn/Indeed) without a request.
3. Dedup on `apply_url_key`; `closed_at` recomputed from listings.
4. Liveness: `HTTP GET apply_url` — closed **iff** 404/410, or a closure phrase in the primary heading, or **JSON-LD `JobPosting.validThrough` in the past** (schema.org property, Date|DateTime). Store the HTTP status + timestamp for `job.txt`.
5. When not on an ATS endpoint: parse `<script type="application/ld+json">` `@type: JobPosting` **first** (validThrough check), fall back to Readability-style text extraction.

### STAGE 1 — embeddings (conditional)
Runs **only** when the estimated total chunks of new jobs in the cycle exceed `PACK_PASSAGES_PER_REQ` (480).
- `call A` (cache key = `(facts_version, model, dimensions)`): the facts blob, `input_type=query`, `truncate=NONE`. The facts blob is token-checked against the embed item limit first; if it exceeds it, it is chunked like a job.
- `call B` (new chunks, batches 32–64): `input_type=passage`, `truncate=NONE`. On `413`: halve the batch and resend.
- `truncate=END` is **never** used anywhere (it would silently cut the tail of German postings).

### STAGE 2 — candidate generation (only on the >480 path)
- Cosine (pure Python) + local BM25, converted to **ranks**, fused with **RRF** `k=60`, `rank_window_size=200` each (Elastic docs formula; Cormack et al., SIGIR 2009).
- Job-level top-N (top-N jobs, then all their chunks); store `chunk_count`.
- Overflow jobs stay `rank_state.ranked_at = NULL`, FIFO by `first_seen_at`; `rank_attempts++`; escalate after `MAX_RANK_ATTEMPTS` cycles (starvation guard).

### STAGE 3 — rerank
```
POST https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-8b/reranking
{"model":"nvidia/nemotron-3.5-rerank-8b",
 "query":{"text":"<profile query>"},
 "passages":[{"text":"<job text>"}],
 "truncate":"NONE"}
```
- `EST_QUERY_TOKENS = ceil(len(query_text) / 2.5)` — fixed for the whole cycle.
- `MAX_CHUNK_TOKENS = PAIR_LIMIT_TOKENS − EST_QUERY_TOKENS − SAFETY_MARGIN_TOKENS`.
- Adaptive density: `min(2.5, (len(query)*N + Σlen(passage)) / usage.prompt_tokens)` — verified relation `prompt_tokens = N × (query + passage)`; refresh the estimate after the first successful response.
- Chunking (only for jobs whose estimate exceeds `MAX_CHUNK_TOKENS`): sliding window, overlap 500 tokens, all chunks in one request (≤ 512).
- **Aggregation policy: `max(logit)`** (default, unvalidated alternative `top2_weighted` is config-gated and may only be enabled after the 20-job eval set).
- `rank_fingerprint = hash(query_text + facts_version)`; stale rankings are recomputed.
- Error map: `400` (undocumented; observed on over-length) → isolate the long passage and resubmit all · `422` (documented “invalid request”) → do NOT chunk; log + fail job · `402` (documented payment/quota) → stop cycle + alert · `429/503` → backoff 2s→10s ×3, never chunk.

### STAGE 4 — tiering
- Relative thresholds within the batch (delta-from-top / quantiles) — logits are unbounded raw values.
- Calibrated on `eval/jobs_20.json` (20 hand-labeled jobs); `run_eval.py` exits non-zero on error > 0.

### STAGE 5 — eligibility (analyzer, user-selected model, full posting, never split)
- Input: the **full original** posting + confirmed facts.
- Output schema (strict when supported; degrade chain per §4):
  ```json
  {"eligibility_verdict": ["ELIGIBLE","INELIGIBLE","UNCLEAR"],
   "disqualifier_quote": "string|null",
   "requirements": [{"text":"","weight":["must","duty","nice"],"fact_ids":[""]}]}
  ```
- Python parser (always applied): strip ```` ``` ```` fences → `json.loads` → validate against the schema → one retry with the violations listed → then `UNCLEAR`.
- Quote verification: normalize **both** texts (remove `\xad`, collapse `\s+`), then assert `disqualifier_quote ⊆ posting`.
- Negation-trap guard: if the ±40-char window around the quote (or a very short quote) contains a negation marker (`nicht`, `kein`, `keine`, `ohne`, `not`, `no`, `never`, `without`) in a non-obligation context → downgrade `INELIGIBLE` to `UNCLEAR`. A full-sentence quote is **not** required.
- Additional rules: `INELIGIBLE` without a verbatim quote → `UNCLEAR`; `ELIGIBLE` with a quote → `UNCLEAR`; `UNCLEAR` → approval mode.
- Persist verdict + quote + fingerprint + chunk_count + rank_attempts.

### STAGE 6 — draft, gates, render, output
1. `draft_letter.py` (drafter, user-selected): template + confirmed facts only; every factual sentence ends with `[FACT-n]`; missing facts become `[[what is missing]]`; requirements with no supporting fact are excluded and reported in `gaps.md`.
2. **Gate 1** `check_letter.py` (deterministic): heading order lock against `cover-letter.template.md`, 0 violations across the 8 `checkDraft` categories, `checkStyle` rules. One retry, then `[[Check this]]` + export blocked (`job.txt`/`gaps.md` still written — “the Report phase always runs”).
3. **Gate 2** `critique_letter.py` (critic, user-selected, different family): Sira thresholds — hallucination ≤ 2, AI-cliché ≤ 3, link/placeholder preservation. One retry, then export blocked.
4. `render_outputs.py`: strip citation markers → `python-docx` (1.2.0) with `keep_with_next` on headings → **read-back** re-open and verify every required section present, no `[[...]]` or `[FACT-n]` remains.
5. Output: `out/{company_name}-{job_title}/{cover_letter.docx, job.txt, gaps.md}`.

---

## 9. Approval flow

- `approval` mode: after tiering, before any LLM call, send a n8n **Telegram/Gmail “Send and Wait for Approval”** message containing: company, title, apply URL, match tier, score, matched skills, detected gaps. Buttons: Approve/Decline (button labels configurable).
- The execution is DB-persisted (n8n Wait node semantics) — no 24-hour MCP cap applies; “Approve Within Chat” one-tap buttons require the instance to be publicly reachable over HTTPS on ports 443/80/88/8443, otherwise link buttons are used.
- `auto` mode: skip the approval node, enforce `dailyCostCapUsd` and the 25-job AI pass cap from `daily_spend`.

---

## 10. Build phases (sequential, each with exit criteria)

| Phase | Deliverable | Exit criteria |
|---|---|---|
| **1. Scaffold** | repo tree per §2, compose/Dockerfile/runners-json/settings/models.yaml | `docker compose up -d --build` healthy; a Python Code node opens `/workspace/config/settings.json` and writes `/workspace/out/_smoke.txt` |
| **2. Ledger** | `ledger.py`, `ingest_jobs.py --init-db`, schema §6 | `tuple(sqlite_version) >= (3,51,3)` asserted; `journal_mode` returns `wal`; backup file appears in `data/backup/` |
| **3. Limiter** | `ratelimit.py` + two parallel scripts hammering it | measured max rate ≤ 40 RPM; no `SQLITE_BUSY` |
| **4. Facts** | `extract_facts.py` → `data/facts.json` | facts are one-claim, human-confirmed; a re-import is idempotent (diff by content) |
| **5. Template** | `template/*` | `check_letter.py` fails on a renamed heading and on an invented number |
| **6. Ingest + score** | STAGE 0–4 | live 200/closed proof; 0 missed exclusions and 0 invented claims on the recorded eval set |
| **7. Rerank** | STAGE 3 | measured `prompt_tokens = N × (query + passage)`; 400-fallback path exercised once |
| **8. Eligibility + draft** | STAGE 5–6 (after the user fills `models.yaml`) | negated-case eval passes; UNCLEAR routes to approval |
| **9. Gates + render** | Gate 1/2 + `render_outputs.py` | a deliberately fabricated number is blocked; read-back passes |
| **10. Approval + modes** | Telegram/Gmail node + mode switch | approve/decline paths both resume correctly |
| **11. End-to-end** | full cycle in `auto` and `approval` | `out/{company}-{title}/` complete; registry and spend ledger updated |

---

## 11. Failure handling

| Failure | Documented response |
|---|---|
| Model stall / gateway timeout | scripts set explicit `httpx` timeouts + 3 retries (these models are not selectable through OpenCode’s provider timeouts) |
| `HTTP 402` from NIM | quota exhausted → stop cycle + alert |
| `HTTP 429/503` | backoff 2s→10s ×3 inside the limiter |
| `HTTP 400` on rerank | isolate long passage, resubmit all (body is empty — log it) |
| `HTTP 422` | schema error → never chunk; fail the job |
| `HTTP 413` on embeddings | halve the batch and resend |
| Analyzer returns `finish_reason: length` / empty content | retry with lower `reasoning_effort` (`high → low → none`) |
| SQLite < 3.51.3 or WAL unavailable | stop; fall back to single-writer queue (documented) |
| Deadlock (3 consecutive blocks) | targeted replan; 2 remediation cycles per milestone → escalate to human |

---

## 12. Security & privacy

- `NODES_EXCLUDE` is not set → `Execute Command` stays disabled (v2 default); all code runs through the sandboxed Python runner.
- Contact fields scrubbed before any external call.
- NVIDIA free tier records prompts/outputs (NVIDIA API Trial Terms of Service) — verify that PDF directly before production use.
- All files English-only.

---

## 13. Documented limitations

1. Live DB never leaves the container volume; the Windows-side file is a **snapshot**, not a live DB — restore requires an explicit import step (not automatic).
2. BM25/RRF only activates on the >480-passage path; in the common path ranking is embedding-free and rerank-only (as designed in v4.2).
3. The ±40-char negation window is a heuristic that only ever downgrades to UNCLEAR (safe direction); its recall is not claimed to be complete.
4. `top2_weighted` aggregation is unvalidated by measurement; default remains `max`.
5. Ranking comparability for chunked jobs is mitigated (job-level top-N + `chunk_count` flag), not eliminated.
6. No LLM model is pinned — quality/threshold behavior depends on the user’s choices; the eval set (20 hand-labeled jobs) and the 8-violation gate are the enforcement.
7. `nvidia/nemotron-3.5-*`, `z-ai/glm-5.3-flash`, `openai/gpt-oss-20b` are absent from the OpenCode/models.dev catalog → raw HTTP with explicit timeouts, never `/models` selection.

---

## 14. Sources (verified Nov 2026)

- NVIDIA OpenAPI (embeddings / reranking / super-vl chat): `docs.api.nvidia.com/nim/reference/...`
- NVIDIA API catalog FAQ (40 RPM, free tier): `build.nvidia.com/api/runtime/content/help-center-faq.yaml`
- NVIDIA API Trial Terms of Service (prompt/output recording, non-production free tier): `assets.ngc.nvidia.com/.../NVIDIA%20API%20Trial%20Terms%20of%20Service.pdf`
- model cards: `build.nvidia.com/nvidia/nemotron-3.5-embed-8b`, `.../nemotron-3.5-rerank-8b`, `.../nemotron-3.5-super-vl-120b-a12b` (Specifications: context 262,144)
- SQLite: `sqlite.org/wal.html` (shared-memory requirement, network-filesystem limits, WAL-reset bug), `sqlite.org/releaselog/3_51_3.html`
- schema.org JobPosting (`validThrough`): `schema.org/JobPosting` (v30.1, 2026-09-16)
- RRF: `elastic.co/docs/reference/elasticsearch/rest-apis/reciprocal-rank-fusion` + Cormack et al., SIGIR 2009 (`plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf`)
- n8n: `docs.n8n.io/changelog/v20-breaking-changes`, `.../task-runners`, `.../set-up-task-runners`, `.../durable-scheduler`, `.../n8n-nodes-base.wait`, `.../n8n-nodes-base.gmail/message-operations` (Send and Wait for Approval), `.../n8n-nodes-base.telegram/message-operations` (Send and Wait for Response)
- Reference implementations: Rolecraft (`github.com/RielJ/rolecraft-ai`), Sira (`github.com/Tiqni/sira`), NextRole (`github.com/tam159/next-role`), arXiv:2605.05257
- Local measurements (this machine, Nov 2026): rerank `usage` scaling (123 → 369), tokenizer ratios, SQLite `busy_timeout` default (5000 ms), catalog membership (83 models)

---

## 15. Generalization & Open-Source Hygiene

- `config/settings.json` ships with domain-agnostic, open location/language/track defaults so any user in any field or location can customize it without editing source code.
- `.gitignore` strictly excludes `.env`, `data/cv_source.docx`, `data/facts.json`, live/backup SQLite snapshots, and `out/` bundles.
- `template/cover_letter_template.docx`, `template/cover-letter.template.md`, `eval/`, and `tests/` use only synthetic multi-domain examples and config-driven placeholders (`{{candidate_name}}`, `{{candidate_header}}`, `{{sender_city}}`).