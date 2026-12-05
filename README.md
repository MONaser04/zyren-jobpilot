# ŽYREN JobPilot (`zyren-jobpilot`)

![n8n](https://img.shields.io/badge/n8n-2.45.0-EA4B71?logo=n8n&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![SQLite WAL](https://img.shields.io/badge/SQLite-%E2%89%A53.51.3%20WAL-003B57?logo=sqlite&logoColor=white)
![NVIDIA NIM](https://img.shields.io/badge/NVIDIA-NIM%20Pipeline-76B900?logo=nvidia&logoColor=white)
![Tests](https://img.shields.io/badge/tests-44%20passing-brightgreen)

> **A domain-agnostic, config-driven job discovery, semantic ranking, contextual eligibility auditing, and template-locked cover-letter generation pipeline — orchestrated by `n8n 2.45.0` and sandboxed Python Task Runners with a durable SQLite WAL ledger.**
>
> **Human-in-the-Loop by design:** ŽYREN JobPilot never submits applications automatically, scrapes behind logins, or fabricates qualifications. It discovers, filters, scores, verifies, and prepares clean per-job application bundles so you review and apply directly.

---

## Table of Contents

- [Key Capabilities](#key-capabilities)
- [System Architecture](#system-architecture)
- [End-to-End Pipeline Flow](#end-to-end-pipeline-flow)
- [Repository Structure](#repository-structure)
- [Quickstart Guide](#quickstart-guide)
- [Customizing for Any Profession or Region](#customizing-for-any-profession-or-region)
- [Model Policy (`config/models.yaml`)](#model-policy-configmodelsyaml)
- [Supported Job Board & ATS Adapters](#supported-job-board--ats-adapters)
- [Execution Modes & Live Dashboard](#execution-modes--live-dashboard)
- [CLI & Operations Reference](#cli--operations-reference)
- [Testing & Filter Calibration](#testing--filter-calibration)
- [Privacy & GitHub Hygiene](#privacy--github-hygiene)
- [Documented Constraints & Troubleshooting](#documented-constraints--troubleshooting)

---

## Key Capabilities

- **General-Purpose & Fully Config-Driven:** Ships with open, specialty-agnostic defaults in `config/settings.json`. Configure any profession, keyword track, city/postal-code allowlist, remote country list, contract exclusions, or CEFR language ceiling without modifying Python source code.
- **Anti-Hallucination Grounding (`[FACT-n]`):** Your CV (`data/cv_source.docx`) is parsed once into atomic, human-confirmed claims in `data/facts.json`. Every factual claim in Stage 6 drafts must cite `[FACT-n]`; missing requirements are surfaced explicitly in `gaps.md` rather than invented.
- **Dual Verification Gates Before DOCX Export:**
  - **Gate 1 (`scripts/check_letter.py`):** Deterministic verifier enforcing locked 9-section order, `[FACT-n]` grounding, numeric/entity verification, banned hedging/clichés, language consistency (`en` / `de`), and single-page DIN A4 bounds (`MAX_TOTAL_CHARS = 2100`, `MAX_BODY_WORDS = 300`, `MAX_ESTIMATED_LINES = 49`).
  - **Gate 2 (`scripts/critic_letter.py`):** Cross-family LLM critic (distinct model family from the primary drafter) auditing against factual drift, ungrounded skills, and template violations with bounded automated repair.
- **21 Board & ATS Adapters + Common Crawl Discovery:** Native support for ATS APIs (Greenhouse, Lever, Ashby, SmartRecruiters, Workable, Recruitee, Personio), remote & regional boards, schema.org `JobPosting` JSON-LD + `validThrough` liveness checks, and automated Common Crawl CDX board discovery.
- **Zero-Truncation Multi-Stage Retrieval:** Uses `nvidia/nemotron-3.5-embed-8b` (`4096`-dim embeddings) fused with pure-Python BM25 via Reciprocal Rank Fusion (`k = 60`), followed by `nvidia/nemotron-3.5-rerank-8b` across chunked full postings (`truncate="NONE"`).
- **Container-Isolated SQLite WAL Durability:** Live database (`/data/sqlite/jobs_ledger.sqlite`) lives strictly on a Linux Docker volume (`jobpilot_sqlite`) inside the VM (never a host bind mount for live WAL mmap locks), checkpointed automatically to `data/backup/jobs_ledger_backup.sqlite`.
- **Resilient Cross-Provider Rate Limiting & Failover:** Database-backed `BEGIN IMMEDIATE` rate limiters enforce NVIDIA NIM (`40 RPM` account-wide) and Google Decisions budgets across retries, circuit breakers, and `HTTP 400/413/422/429/503` recovery paths.

---

## System Architecture

```mermaid
flowchart TB
    subgraph HOST["Host Workspace (Bind Mount -> /workspace)"]
        ENV[".env (gitignored secrets)"]
        CFG["config/settings.json & config/models.yaml"]
        TPL["template/cover_letter_template.docx & *.md"]
        DATA["data/facts.json & data/cv_source.docx"]
        OUT["out/Tier_A|B|C/{company}-{title}/"]
        BKP["data/backup/jobs_ledger_backup.sqlite"]
    end

    subgraph DOCKER["Docker Compose Runtime"]
        N8N["job-agent-n8n (n8nio/n8n:2.45.0)<br/>127.0.0.1:5678 • Schedules • Gmail HITL • Webhook"]
        RUN["job-agent-runners (Dockerfile.runners / n8nio/runners:2.45.0)<br/>Python 3.13 Task Runner • python-docx • lxml • httpx • pydantic"]
        VOL[("jobpilot_sqlite (Linux Volume)<br/>/data/sqlite/jobs_ledger.sqlite (WAL)")]
    end

    subgraph APIS["External Services"]
        ATS["Job Boards & ATS Endpoints<br/>(AtsLimiter • Blocked-Host Guard)"]
        GDG["Google Decisions API<br/>(gemini-decision-1)"]
        NIM["NVIDIA NIM API<br/>(Embed • Rerank • Analyzer • Drafter • Critic)"]
    end

    N8N <-->|"Broker / Task Protocol (:5679)"| RUN
    RUN <--> VOL
    RUN <--> HOST
    RUN -->|"Stage 0 Ingest"| ATS
    RUN -->|"Gate 0 Screening"| GDG
    RUN -->|"Stages 1-6 + Gate 2"| NIM
    N8N -->|"Approval Mode Notification"| OUT
```

### Container Security & Task Runner Model (Path B)

- `job-agent-n8n` keeps `Execute Command` disabled (default `n8n 2.45.0` posture) and delegates Python execution to `job-agent-runners` via `N8N_RUNNERS_MODE=external`.
- File access is restricted to `/workspace`, while live SQLite writes remain inside the container-local Linux volume `/data/sqlite`.
- `Dockerfile.runners` pins Python dependencies (`python-docx==1.2.0`, `lxml==6.1.3`, `httpx==0.28.1`, `pydantic==2.11.0`, `pypdf==5.3.0`) inside `/opt/runners/task-runner-python`.

---

## End-to-End Pipeline Flow

| Stage | Module | Purpose | Key Outputs & Guarantees |
|---|---|---|---|
| **CV Extraction** | `scripts/extract_facts.py` | Parse `data/cv_source.docx` into atomic `[FACT-n]` claims | Saves `data/facts.json` + syncs `facts` / `facts_meta` tables |
| **Stage 0: Ingest** | `scripts/ingest_jobs.py` | Fetch enabled boards + Common Crawl ATS discovery, deduplicate, check `validThrough` liveness, run deterministic hard pre-filters (`stage0:v3`) | Deduplicated `jobs` & `job_listings` rows; per-board cooldown checkpoints; stage0 exclusion reasons |
| **Gate 0: Decision Gate** | `scripts/decision_gate.py` | Fast structured suitability pre-screen via Google `gemini-decision-1` before heavy embeddings/LLM calls | Filters obvious mismatches when high confidence meets configured thresholds |
| **Stage 1–2: Retrieval** | `scripts/score_jobs.py` | When pending passages exceed `rerankPassageThreshold` (`480`), embed with `nvidia/nemotron-3.5-embed-8b`, compute BM25, and fuse via RRF (`k=60`) | Candidate job shortlist; newest-day-first ordering + `maxRankAttempts` starvation guard |
| **Stage 3–4: Rerank & Tiering** | `scripts/rerank_jobs.py` | Score full chunked postings (`truncate="NONE"`) with `nvidia/nemotron-3.5-rerank-8b` and bucket into `A` / `B` / `C` | Relative batch normalization, optional priority-1 boost, optional track gate |
| **Stage 5: Eligibility** | `scripts/eligibility.py` | Full-posting semantic audit via analyzer fallback chain; verifies verbatim `disqualifier_quote` + ±40-char negation-trap guard | Persists `ELIGIBLE`, `INELIGIBLE`, or `UNCLEAR` in `eligibility` |
| **Stage 6: Draft, Gates & Export** | `scripts/draft_letter.py`, `check_letter.py`, `critic_letter.py`, `export_bundle.py` | Cite confirmed `[FACT-n]` into 15 slots, run Gate 1 + cross-family Gate 2 + repair/condense loop, populate sender placeholders, render DOCX | Writes `out/Tier_{A\|B\|C}/{company}-{title}/{cover_letter.docx, job.txt, gaps.md}` (blocks DOCX if gates fail, always writes report files) |
| **Maintenance** | `scripts/maintenance.py` | Runs `PRAGMA wal_checkpoint(TRUNCATE)`, `PRAGMA integrity_check`, cleans orphaned `.tmp_*`/`.old_*` staging directories older than `stale_hours` (default `24.0`h), and writes an atomic backup snapshot | Verifies SQLite health and refreshes `data/backup/jobs_ledger_backup.sqlite` |

---

## Repository Structure

```text
zyren-jobpilot/
├── .env.example                      # Template environment file (copy to .env)
├── .gitignore                        # Protects .env, CV/facts, SQLite snapshots, and out/
├── docker-compose.yml                # n8n:2.45.0 + runners:2.45.0 + jobpilot_sqlite volume
├── Dockerfile.runners                # Custom Python task-runner image with pinned packages
├── n8n-task-runners.json             # Runner builtins/stdlib/external allowlist
├── PLAN.md                           # Technical architecture & engineering contract
├── README.md                         # Project documentation
├── config/
│   ├── settings.json                 # General-purpose pipeline, filter, board & profile settings
│   └── models.yaml                   # LLM fallback chains, family policy & model capabilities
├── template/
│   ├── cover_letter_template.docx    # Clean DIN A4 Word template with {{slots}} & sender placeholders
│   ├── cover-letter.template.md      # Locked 9-section layout contract (DE/EN)
│   └── cover-letter.rules.md         # Grounding, style, and anti-cliché rules
├── workflows/
│   ├── daily_job_pipeline.json       # Scheduled daily run + staged execution + Gmail HITL
│   ├── live_dashboard.json           # Webhook-served live HTML dashboard & mode switcher
│   └── weekly_maintenance.json       # Weekly cleanup & backup schedule
├── data/
│   ├── facts.example.json            # Sanitized sample schema for confirmed candidate facts
│   └── backup/                       # Destination for jobs_ledger_backup.sqlite (.gitkeep tracked)
├── out/                              # Generated application bundles Tier_A/B/C (.gitkeep tracked)
├── eval/
│   ├── jobs_20.json                  # 20 multi-domain benchmark jobs (9 eligible / 11 excluded)
│   ├── eligibility_cases.json        # Negation-trap & constraint audit benchmark cases
│   └── run_eval.py                   # Offline Stage 0 filter & BM25/RRF calibration runner
├── scripts/
│   ├── common/
│   │   ├── decisions.py              # Google Decisions API client & payload validation
│   │   ├── envutil.py                # Fallback .env reader for CLI & runner invocations
│   │   ├── filters.py                # Config-driven Stage 0 hard pre-filters (stage0:v3)
│   │   ├── jsonutil.py               # Fence stripping & JSON schema validation
│   │   ├── ledger.py                 # SQLite WAL connect, version check (>=3.51.3), snapshot backup
│   │   ├── models.py                 # ModelRouter, circuit breakers, structured-output stepdown
│   │   ├── ratelimit.py              # NimLimiter, GoogleLimiter, AtsLimiter
│   │   ├── textnorm.py               # Soft-hyphen stripping & whitespace normalization
│   │   └── tokens.py                 # Token estimation & adaptive prompt density calibration
│   ├── extract_facts.py
│   ├── ingest_jobs.py
│   ├── decision_gate.py
│   ├── score_jobs.py
│   ├── rerank_jobs.py
│   ├── eligibility.py
│   ├── draft_letter.py
│   ├── check_letter.py
│   ├── critic_letter.py
│   ├── export_bundle.py
│   ├── dashboard_stats.py
│   ├── maintenance.py
│   └── run_pipeline.py
└── tests/                            # 44-test unittest suite covering gates, caching, resilience & stages
```

---

## Quickstart Guide

### 1. Prerequisites

- **Docker & Docker Compose** (with Linux containers enabled)
- **NVIDIA NIM API Key** (`build.nvidia.com`) — required for Nemotron embeddings, reranking, eligibility auditing, drafting, and critic gates
- **Google Gemini API Key** (`aistudio.google.com`) — required only when `decisionGate.enabled` is `true`
- **Gmail OAuth credential in n8n** *(optional)* — used only for "Send and Wait for Approval" notifications in `approval` / `auto_smart` modes

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and populate your own credentials (on PowerShell: `Copy-Item .env.example .env`; on Linux/macOS: `cp .env.example .env`):

Generate a 64-character hex secret for `N8N_RUNNERS_AUTH_TOKEN`:

- **PowerShell:** `-join ((1..32) | ForEach-Object { '{0:x2}' -f (Get-Random -Maximum 256) })`
- **Linux/macOS (`openssl`):** `openssl rand -hex 32`

| Variable | Required | Purpose |
|---|---|---|
| `N8N_RUNNERS_AUTH_TOKEN` | Yes | Shared secret between `job-agent-n8n` and `job-agent-runners` |
| `N8N_ENCRYPTION_KEY` | Recommended | Deterministic n8n credential encryption key across container recreations |
| `GENERIC_TIMEZONE` / `TZ` | Optional | Local schedule timezone (defaults to `Europe/Berlin` in `docker-compose.yml`) |
| `NVIDIA_API_KEY` | Yes | API key for NVIDIA NIM (`embeddings`, `reranking`, `chat/completions`) |
| `GEMINI_API_KEY` | Conditional | API key for Google Decisions Gate (`decisionGate.enabled: true`) |
| `APPROVAL_EMAIL` | Optional | Recipient email read via `get_secret("APPROVAL_EMAIL")` for n8n Gmail HITL approval notifications |

### 3. Build and Start the Stack

```powershell
docker compose up -d --build
```

Verify both containers report healthy (`job-agent-n8n` and `job-agent-runners`):

```powershell
docker compose ps
```

Open n8n at `http://127.0.0.1:5678`.

### 4. Initialize the SQLite Ledger & Preflight Boards

Run inside the `job-agent-runners` container:

```powershell
docker exec job-agent-runners /opt/runners/task-runner-python/.venv/bin/python /workspace/scripts/ingest_jobs.py --init-db
docker exec job-agent-runners /opt/runners/task-runner-python/.venv/bin/python /workspace/scripts/ingest_jobs.py --preflight
```

### 5. Extract & Confirm Your CV Facts

1. Place your own CV at `data/cv_source.docx` *(gitignored)*.
2. Extract atomic claims and inspect them:

```powershell
docker exec job-agent-runners /opt/runners/task-runner-python/.venv/bin/python /workspace/scripts/extract_facts.py
```

3. Mark confirmed facts (see `data/facts.example.json` for schema format) and optionally exclude any claims you do not want cited:

```powershell
docker exec job-agent-runners /opt/runners/task-runner-python/.venv/bin/python /workspace/scripts/extract_facts.py --confirm all
```

> Never fabricate or manually inflate facts in `data/facts.json`: every factual sentence generated in a cover letter is strictly checked against this file.

### 6. Customize Your Cover-Letter Template (`template/`)

`template/cover_letter_template.docx` comes clean with neutral placeholder values and a `1x1` white pixel placeholder image (`word/media/image1.jpg`). Before generating real letters:

- Set `profile.displayName`, `profile.headerLine`, and `profile.senderCity` in `config/settings.json` — `scripts/export_bundle.py` automatically replaces `{{candidate_name}}`, `{{candidate_header}}`, and `{{sender_city}}` during export.
- Optionally open `template/cover_letter_template.docx` in Word/LibreOffice to customize typography, layout, or replace the signature image inside the footer/signoff (`word/media/image1.jpg` / `.jpeg` / `.png`) while keeping all 15 `{{...}}` content slots intact.

### 7. Import n8n Workflows

In the n8n UI (`http://127.0.0.1:5678`), import and publish the workflows from `workflows/`:

- `workflows/daily_job_pipeline.json` — `ZYREN JobPilot - Daily Job Pipeline & Gmail Approval` (Daily `09:00` schedule + manual trigger)
- `workflows/live_dashboard.json` — `ZYREN JobPilot - Live Dashboard` (Webhook at `http://localhost:5678/webhook/jobpilot-dashboard`)
- `workflows/weekly_maintenance.json` — `ZYREN JobPilot - Weekly Ledger Maintenance` (Weekly Sunday `03:00` schedule + manual trigger)

---

## Customizing for Any Profession or Region

All personal preferences and hard constraints live in `config/settings.json`. Out of the box, location, language, student-status, and track-gate constraints are **open/disabled** so nothing is filtered out accidentally before you configure your profile.

| Config Path | What It Controls | Example Customization |
|---|---|---|
| `profile.displayName` / `headerLine` / `senderCity` | Sender name, single-line header (`Name \| City \| Email \| Link`), and signoff city in exported `.docx` files | `"Ada Lovelace"`, `"Ada Lovelace \| London, UK \| ada@example.com"`, `"London"` |
| `profile.headline` / `preferredDomains` | Boosts semantic Stage 1–3 query alignment for your target field | `"Machine Learning Engineer & Python Developer"`, `["ai", "backend", "mlops"]` |
| `profile.primaryTrackKeywords` / `secondaryTrackKeywords` / `offTrackTitleKeywords` | Optional domain keywords used when `scoring.enforceTrackGate` is `true` | `["python", "ml", "backend"]`, `["data", "devops"]`, `["sales", "hr", "cleaning"]` |
| `filters.employment.priority1` / `priority2` / `forbidden` | Contract type prioritization and hard exclusions (`excludeFulltimeUnlessStudentOrPartTime`) | Keep `false` for standard full-time roles; set `true` for student/part-time job searches |
| `filters.location` | Toggle `allowAnyOnsite`, `onsiteHybridAllowedCities`, postal prefix/range, `allowAnyRemote`, `remoteAllowedCountries` | `{"allowAnyOnsite": false, "onsiteHybridAllowedCities": ["berlin", "potsdam"], "allowAnyRemote": false, "remoteAllowedCountries": ["germany", "deutschland"]}` |
| `filters.studentStatus` | Optional guards for working-student applicants (`excludeFachstudiumOnly`, `excludeCompletedCsStemDegree`, `excludedDegreeKeywords`) | Set `true` only if you need pre-degree working-student filtering |
| `filters.languageCeiling` | Optional CEFR cap (`maxCefr`: `"A1"`–`"C2"`, `checkedLanguages`, `exemptLanguages`) | Set `enabled: true, maxCefr: "B2"` to filter jobs requiring C1/C2 fluency in specific languages |
| `decisionGate` | Turn Gate 0 on/off (`enabled`), tune confidence thresholds, RPM/TPM limits, or switch `decisionGate.enabled: false` to skip Google Decisions API | Requires `GEMINI_API_KEY` when `enabled: true` |
| `boards` & `atsDiscovery` | Configure target company ATS boards and Common Crawl CDX auto-discovery (`greenhouse`, `lever`, `ashby`, `personio`, `workable`, `recruitee`) | Add your target industry employers' Greenhouse/Lever/Ashby endpoints |

---

## Model Policy (`config/models.yaml`)

`config/models.yaml` defines role-specific NVIDIA NIM fallback chains, retrieval models, context windows, and reasoning parameters:

| Role | Configured Chain / Model | Family Separation Rule |
|---|---|---|
| **Analyzer (Stage 5)** | `minimaxai/minimax-m3.1-flash` → `mistralai/mistral-large-4-1t-a52b` → `nvidia/nemotron-3.5-super-vl-120b-a12b` | Primary family (`minimaxai`) differs from Critic (`nvidia`) |
| **Drafter (Stage 6)** | `mistralai/mistral-large-4-1t-a52b` → `minimaxai/minimax-m3.1-flash` → `nvidia/nemotron-3.5-super-vl-120b-a12b` | If Drafter falls back to `nvidia`, `same_family_degraded = true` forces human approval |
| **Critic (Gate 2)** | `nvidia/nemotron-3.5-super-vl-120b-a12b` *(fixed)* | Always verifies drafts from a separate family when healthy |
| **Embeddings (Stage 1)** | `nvidia/nemotron-3.5-embed-8b` | `4096` dimensions, `truncate="NONE"` |
| **Reranker (Stage 3)** | `nvidia/nemotron-3.5-rerank-8b` | Token-budget packed (`PAIR_LIMIT_TOKENS = 10240`), `truncate="NONE"` |

- Congestion/server errors (`HTTP 404`, persistent `429`, `500/502/503/504`, network timeouts) rotate safely through fallback models via per-model cooldown circuit breakers (`common/models.py`).
- Unsupported `response_format` (`HTTP 400/422`) degrades in-place on the **same model**: `json_schema` strict → `json_object` → raw text + Python fence/schema parser (`common/jsonutil.py`).
- `HTTP 401/402/403` stops cleanly instead of spinning across fallback models.

---

## Supported Job Board & ATS Adapters

Registered in `_BOARD_ADAPTERS` (`scripts/ingest_jobs.py`):

| Category | Supported `type` Values |
|---|---|
| **Company ATS APIs** | `greenhouse`, `lever`, `ashby`, `smartrecruiters`, `workable`, `recruitee`, `personio` |
| **Public Boards & Aggregators** | `arbeitnow`, `himalayas`, `jobicy`, `remoteok`, `weworkremotely`, `workingnomads`, `remotive`, `4dayweek`, `workingstudentjobs`, `germantechjobs`, `backinjob`, `bund` |
| **Generic Feeds** | `jsonld` (schema.org `JobPosting`), `rss` |

`blockedHosts` in `config/settings.json` prevents requests to restricted portals such as `linkedin.com` and `indeed.com` (including redirects).

---

## Execution Modes & Live Dashboard

Set `"mode"` and `"approval.pauseForGmail"` in `config/settings.json`, pass `--mode` / `--pause-for-gmail` to `run_pipeline.py`, or toggle directly in the Live Dashboard:

| Profile Name | `settings.json` Values | Behavior |
|---|---|---|
| **Approval** (`approval`) | `"mode": "approval"`, `"pauseForGmail": true` | Stops before Stage 6 export until human approves via Gmail HITL or `--record-approval` |
| **Auto Smart** (`auto_smart`) | `"mode": "auto"`, `"pauseForGmail": true` | Exports clean Tier A/B jobs automatically; pauses on Gmail for `UNCLEAR`, `gaps.md` missing requirements, or `same_family_degraded` |
| **Auto Full** (`auto_full`) | `"mode": "auto"`, `"pauseForGmail": false` | Exports all qualifying bundles without Gmail pauses while **still enforcing Gate 1, Gate 2, and `approval_required` flags in `job.txt`** |

### Live Dashboard Webhook & SQLite Ledger

Once `workflows/live_dashboard.json` is active in n8n:

- **Interactive HTML Dashboard:** `http://localhost:5678/webhook/jobpilot-dashboard`
- **JSON Stats Endpoint:** `http://localhost:5678/webhook/jobpilot-dashboard?format=json`
- **1-Click Mode Switching:** `http://localhost:5678/webhook/jobpilot-dashboard?set_mode=approval` (also supports `auto_smart` and `auto_full`)
- Displays ledger counts, Stage 0 & Gate 0 exclusion breakdowns with human-readable reasons, Tier A/B/C pipeline readiness, bundle status (`out/`), and live execution controls.

<details>
<summary><strong>SQLite WAL Ledger Schema (13 Tables in <code>scripts/common/ledger.py</code>)</strong></summary>

| Table | Purpose |
|---|---|
| `jobs` | Deduplicated job postings (`apply_url_key` UNIQUE, `title_key`, `posted_day`, `valid_through`, `liveness_status`) |
| `job_listings` | Source-specific provenance (`(source_id, external_id)` UNIQUE, `last_seen_at`) |
| `job_chunks` | Chunked posting segments + `4096`-dim embedding BLOBs |
| `facts` / `facts_meta` | Atomic confirmed candidate facts (`FACT-n`) + monotonic `facts_version` & `facts_blob_hash` |
| `rank_state` | Rerank logits, normalized tiers (`A`/`B`/`C`), `rank_fingerprint`, and starvation retry counter (`rank_attempts`) |
| `eligibility` | Stage 0, Gate 0 Decision Gate, and Stage 5 analyzer verdicts, quotes, and fingerprints |
| `api_rate_state` / `daily_spend` | DB-locked API pacing (`NimLimiter` / `GoogleLimiter`) and daily usage counters |
| `outputs` / `output_facts` | Exported bundle paths, gate flags, human approval decisions, and cited fact snapshots |
| `runs` / `source_state` | Pipeline execution history and per-board ingest checkpoints / cooldowns / circuit breakers |

</details>

---

## CLI & Operations Reference

Run commands inside `job-agent-runners` so they use the container's `/data/sqlite/jobs_ledger.sqlite` volume and `/opt/runners/task-runner-python/.venv/bin/python`:

```powershell
# Full end-to-end run (with optional force-ingest and limits)
docker exec job-agent-runners /opt/runners/task-runner-python/.venv/bin/python /workspace/scripts/run_pipeline.py --mode auto --pause-for-gmail --force-ingest

# Stage-by-stage orchestration (matches n8n daily_job_pipeline.json nodes)
docker exec job-agent-runners /opt/runners/task-runner-python/.venv/bin/python /workspace/scripts/run_pipeline.py --stage ingest --force-ingest
docker exec job-agent-runners /opt/runners/task-runner-python/.venv/bin/python /workspace/scripts/run_pipeline.py --stage decision --run-id <RUN_ID>
docker exec job-agent-runners /opt/runners/task-runner-python/.venv/bin/python /workspace/scripts/run_pipeline.py --stage score --run-id <RUN_ID>
docker exec job-agent-runners /opt/runners/task-runner-python/.venv/bin/python /workspace/scripts/run_pipeline.py --stage rerank --run-id <RUN_ID>
docker exec job-agent-runners /opt/runners/task-runner-python/.venv/bin/python /workspace/scripts/run_pipeline.py --stage eligibility --run-id <RUN_ID>
docker exec job-agent-runners /opt/runners/task-runner-python/.venv/bin/python /workspace/scripts/run_pipeline.py --stage export --run-id <RUN_ID>

# Record manual approval / rejection for a queued job
docker exec job-agent-runners /opt/runners/task-runner-python/.venv/bin/python /workspace/scripts/run_pipeline.py --record-approval --job-id <JOB_ID> --decision approved --reason "Reviewed manually"

# Render dashboard HTML or JSON snapshot from CLI (optionally switching mode profile)
docker exec job-agent-runners /opt/runners/task-runner-python/.venv/bin/python /workspace/scripts/dashboard_stats.py --format html
docker exec job-agent-runners /opt/runners/task-runner-python/.venv/bin/python /workspace/scripts/dashboard_stats.py --set-mode auto_smart --format json

# Run maintenance cleanup + VACUUM + backup snapshot
docker exec job-agent-runners /opt/runners/task-runner-python/.venv/bin/python /workspace/scripts/maintenance.py
```

---

## Testing & Filter Calibration

Run the full deterministic test suite (`44` tests across `6` modules — network-free, using mocked HTTP transports and temporary SQLite databases):

```powershell
docker exec job-agent-runners /opt/runners/task-runner-python/.venv/bin/python -m unittest discover -s /workspace/tests -v
```

| Test Module | Count | Coverage Focus |
|---|---|---|
| `tests/test_cache_and_memory.py` | 5 | Bounded SHA-256 caches, SQLite memory pragmas, backup throttling, dashboard SQL |
| `tests/test_dashboard_stats.py` | 4 | Mode switching, HTML/XSS escaping, reason label mapping, empty-DB handling |
| `tests/test_decision_gate.py` | 10 | Google Decisions API contract, RPM/daily limiters, NVIDIA 422 safety fallback, SmartRecruiters backfill |
| `tests/test_model_resilience.py` | 7 | Circuit breakers, failover chains, recovery waves, partial outage isolation |
| `tests/test_pipeline_root_fixes.py` | 10 | Stage 0 v3 filters, negation-trap guard, Stage 4 track gate, Gate 1 & 2 rules, staged n8n orchestration |
| `tests/test_pipeline_upgrades.py` | 8 | All board/ATS adapters, Common Crawl CDX discovery, newest-day priority, Remotive quota, approval flow |

Run the 20-job multi-domain Stage 0 filter & BM25/RRF ranking calibration against the sanitized sample facts:

```powershell
docker exec job-agent-runners /opt/runners/task-runner-python/.venv/bin/python /workspace/eval/run_eval.py --facts-path /workspace/data/facts.example.json
```

`eval/run_eval.py` exits with code `0` only when `error_count == 0` across all 20 benchmark postings.

---

## Privacy & GitHub Hygiene

Before publishing or committing to a public repository:

- `.gitignore` excludes `.env`, `.env.*` (keeping `.env.example`), `data/cv_source.docx`, `data/facts.json` (keeping `data/facts.example.json`), `data/*.sqlite*`, `data/backup/*`, `out/*`, and cache/temp files.
- Keep your personal `.env`, `data/cv_source.docx`, `data/facts.json`, SQLite backups, and `out/` folders strictly local — never force-add (`git add -f`) them.
- Third-party API notice: review the terms of NVIDIA NIM (`build.nvidia.com`) and Google AI Studio (`aistudio.google.com`) regarding trial/free-tier prompt logging before sending sensitive personal documents in production.

---

## Documented Constraints & Troubleshooting

- **SQLite live volume vs. Windows/macOS bind mount:** Never point `--db-path` directly at a bind-mounted host path while WAL mode is active; always run the live DB inside `jobpilot_sqlite` (`/data/sqlite/jobs_ledger.sqlite`). `data/backup/jobs_ledger_backup.sqlite` is a consistent snapshot backup created via SQLite's online backup API.
- **SQLite minimum version:** `scripts/common/ledger.py` requires SQLite `>= 3.51.3` to avoid historical WAL-reset corruption bugs.
- **Conditional embeddings path:** Stage 1 embeddings (`nemotron-3.5-embed-8b`) + BM25/RRF only execute when pending candidate chunks exceed `scoring.rerankPassageThreshold` (`480`); smaller batches go directly to Stage 3 full-posting reranking.
- **Task Runner environment isolation:** `n8n` runners do not leak all shell variables to Code nodes automatically (`N8N_BLOCK_RUNNER_ENV_ACCESS`); Python scripts read credentials safely from `/workspace/.env` via `scripts/common/envutil.py`.
- **Backup lock errors or stale runs:** If a run is interrupted mid-flight, re-run `scripts/maintenance.py` (or `--stage ingest --force-ingest`) to clear stale running markers cleanly.
