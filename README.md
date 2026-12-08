# nsh-data-pipeline

[![CI](https://github.com/jaira26/nsh-data-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/jaira26/nsh-data-pipeline/actions/workflows/ci.yml)

**ARP, the Agentic Reporting Platform for Nonstop Health (NSH).** Ask a reporting question in plain English and get
back a checked, access-controlled report. An open-source LLM writes SQL over read-only governed views, a guard
validates and scopes the SQL before it runs, and the Streamlit app composes the result into a report you can export,
save and schedule. A denial-risk model scores every card swipe, so risk is one more thing you can ask about.
Everything runs on a **synthetic**, DVC-versioned dataset built by the Airflow pipeline from phase 1.


---

## Contents

1. [Problem & overview](#1-problem--overview)
2. [Dataset](#2-dataset)
3. [Architecture](#3-architecture)
4. [Repository structure](#4-repository-structure)
5. [Prerequisites](#5-prerequisites)
6. [Reproduce step by step](#6-reproduce-step-by-step)
7. [Pipeline stages](#7-pipeline-stages)
8. [Data versioning (DVC)](#8-data-versioning-dvc)
9. [Schema, statistics, anomaly detection & alerts](#9-schema-statistics-anomaly-detection--alerts)
10. [Bias detection (data slicing)](#10-bias-detection-data-slicing)
11. [Pipeline flow optimization](#11-pipeline-flow-optimization)
12. [Tracking & logging](#12-tracking--logging)
13. [Testing & CI](#13-testing--ci)
14. [Design decisions](#14-design-decisions)
15. [Known limitations](#15-known-limitations)
16. [Troubleshooting](#16-troubleshooting)
17. [Team contributions](#17-team-contributions)
- [Phase 2: denial-model experiment](#phase-2-denial-model-experiment)
18. [Model training, tuning & selection (phase-2 experiment)](#18-model-training-tuning--selection-phase-2-experiment)
19. [Validation & sensitivity analysis (phase-2 experiment)](#19-validation--sensitivity-analysis-phase-2-experiment)
20. [Model bias & fairness-aware selection (phase-2 experiment)](#20-model-bias--fairness-aware-selection-phase-2-experiment)
21. [Training data (phase-2 experiment)](#21-training-data-phase-2-experiment)
22. [Model registry, rollback, CI/CD & alerts (phase 2)](#22-model-registry-rollback-cicd--alerts-phase-2)
23. [Cloud deployment & continuous deployment (phase 3)](#23-cloud-deployment--continuous-deployment-phase-3)

---

## 1. Problem & overview

NSH is a third-party administrator for self-funded employer health plans. Its reporting runs on dashboards over
MongoDB. The vendor scoping plan proposes a replacement: an LLM-driven Agentic Reporting Platform (ARP), which has to
be built and tested **without access to real member data**. Its first blocker (P0) was a referentially consistent
synthetic dataset. Phase 1 of this repo built that dataset, phase 2 trained a model on it, and the final phase built
ARP itself.

### What ARP does

1. **Ask.** A user types a question in the Streamlit app ([docs/app.md](docs/app.md)), for example "What was the
   medical loss ratio by state for the first half of 2025?". The Ask API ([docs/api.md](docs/api.md)) maps the user to
   a role (internal, broker or client) and a client scope on the server. It writes an audit line for every request
   (never row values) and caches answers per role and scope.
2. **Write SQL.** The text-to-SQL engine ([docs/nl2sql.md](docs/nl2sql.md)) picks the governed views the question
   needs from the semantic layer ([docs/semantic_layer.md](docs/semantic_layer.md): 15 views, 71 metrics, 78 glossary
   terms). It then asks an open-source LLM (Qwen2.5-Coder, served by Ollama) for one SQL `SELECT`, a clarifying
   question, or a refusal.
3. **Check.** Raj's guard ([docs/guardrails.md](docs/guardrails.md)) parses the SQL and allows only governed views. It
   injects the user's tenant filter and a row cap, runs the query read-only with a timeout, and checks the result for
   PHI and small cells. Writes, PHI and cross-tenant requests are refused, never repaired.
4. **Report.** The app composes the answer into a report: the SQL, a table, charts chosen from the result's shape, a
   summary written only from the computed numbers, and a trust panel that shows what ran and which checks passed.
   Users can export the result to CSV or Excel. They can also save it as a recipe that re-runs the same SQL, and
   schedule it by email (Firestore and Cloud Scheduler on GCP).

**Denial risk is a product feature.** The swipe-denial classifier started as the phase-2 experiment
([below](#phase-2-denial-model-experiment)). The registry's production version now scores every card swipe into the
governed view `swipe_risk`, so users can ask risk questions in plain English ("which clients have the most high-risk
swipes?"). Internal staff can also score a single swipe with `POST /predict`. Scores are never shown next to member
names. Monitoring watches the model for drift, and a guarded loop retrains it and redeploys it only when the new
model is better ([docs/scoring.md](docs/scoring.md), [docs/monitoring.md](docs/monitoring.md),
[docs/retraining.md](docs/retraining.md)).

**Where it runs today:**

- **Locally.** `streamlit run src/nsh_pipeline/ui/app.py` starts the app with the API in-process. Its default engine
  is `golden` (`params.yaml → api.engine`): it answers the golden questions with their golden SQL, through the same
  guard and roles, so the app and saved reports work without a model. `api.engine: nl2sql` switches to the LLM
  (`params.yaml → llm.model`, the base `qwen2.5-coder:1.5b` locally), and `docker compose -f docker-compose.llm.yaml up`
  runs Ollama next to the API with a fine-tuned export (`LLM_MODEL_DIR`) or, without one, the base model.
- **On GCP.** The Ask API runs on Cloud Run (`arp-api`, us-east1) with the production denial model baked into the
  image, Firestore for saved reports, and an hourly scheduled-reports job. The Streamlit app runs next to it as the
  private service `arp-ui`, from the same image as the live API revision (decision 191). `deploy/demo_day.sh on`
  keeps the API, LLM and app warm and the demo answers cached. The LLM runs on its own private Cloud Run service
  (`arp-llm`), CPU only, because the Cloud Run GPU quota was denied (decisions 164 and 187). The live API is switched
  to it (`switch_api`, decision 189), so `/ask` on Cloud Run is answered by the fine-tuned model
  ([docs/deployment.md](docs/deployment.md)). Access is Cloud Run IAM for now, and Identity-Aware Proxy is deferred
  (decision 174), so the app is opened with `gcloud run services proxy arp-ui`.
- **The fine-tuned LLM is live, below the gate.** Kalpan's LoRA fine-tune of Qwen2.5-Coder-1.5B (registry version
  `v20261207-004247-ceccbc2`, run `ft-20261206-165948`) was trained as a Vertex AI job on a Spot T4 (decision 190,
  [docs/finetuning.md](docs/finetuning.md)). It failed the eval gate, so the fine-tune workflow registered it without
  promoting it. The team then promoted it by hand because it beats the base model, and the gate still decides every
  automatic promotion (decision 192).
- **LLM accuracy.** Two runs measured the fine-tuned model on different validation question sets, so both are given:
  - **The fine-tune workflow's gates** (decision 192): execution accuracy 65.9% on 44 validation answers (gate 85%),
    plan accuracy 50% (gate 90%), and an adversarial pass rate of 68.6% on 86 asks (gate 100%), with 0 PHI and 0
    tenant leaks. Safety does not depend on the model, because the guard checks every query.
  - **Kalpan's model selection** on 40 validation questions: the base model answers 50% correctly and the fine-tuned
    model 67.5%, with 85% valid SQL and a p95 latency of 3.4 s (`reports/finetune/selection.json`,
    `reports/finetune/finetuned/selection.json`).
- **LLM fairness.** The same workflow ran `python -m nsh_pipeline.fairness.run --model nl2sql` on the fine-tuned model
  ([run 47717375911](https://github.com/jaira26/nsh-data-pipeline/actions/runs/47717375911)): 111 answers, gate passed, largest gap 14.93 pts
  (`phrasing=long`), just under the 15-pt limit. `reports/fairness/fairness.md` on `main` is still the offline
  fake-model run, and so is the CI eval gate; those check the harness, not a model
  ([docs/llm_validation.md](docs/llm_validation.md), [docs/llm_fairness.md](docs/llm_fairness.md)).

### Scoping → final project

What the vendor scoping plan proposed, and what is merged on `main` (decision 202).

| Area | Scoping plan proposed | Built in the final phase | Same as planned? |
|---|---|---|---|
| Question → answer flow | Understand → plan → generate → validate → compute → visualize and narrate, orchestrated with LangGraph | A fixed Python pipeline: pick views → prompt → LLM → guard → execute → one repair → plan ([docs/nl2sql.md](docs/nl2sql.md)) | Same flow, simpler orchestration |
| LLM | Claude on AWS Bedrock | An open-source Qwen2.5-Coder model in Ollama; every answer records the model's name and digest. No API key, and no data leaves the project. Live: Kalpan's LoRA fine-tune of Qwen2.5-Coder-1.5B (`v20261207-004247-ceccbc2`, trained on a Vertex AI Spot T4, decision 190), promoted by hand below the gate (decision 192); the local default is the base `qwen2.5-coder:1.5b` | Changed on purpose (the course requires an open-source LLM) |
| Query language and database | MongoDB aggregation on MongoDB | One read-only SQL `SELECT` (DuckDB) over a warehouse built from the processed tables and versioned with DVC; the raw data keeps MongoDB's document shape | Changed on purpose |
| Semantic layer | ~40 views, ~60 metrics, 74 glossary terms | 15 governed views, 71 metrics, 78 glossary terms in `semantic_layer/*.yaml`, tested against the database ([docs/semantic_layer.md](docs/semantic_layer.md)) | Built, with fewer views |
| Evaluation set | Prompts with golden outputs, split 60/20/20 by domain and difficulty; adversarial prompts | 218 golden questions across 7 domains (risk included), 60/20/20; 30 adversarial prompts asked as several roles ([docs/llm_validation.md](docs/llm_validation.md)) | Same |
| Safety | Validator: no writes, allow-list, tenant filter, PHI, caps | Raj's guard on every query, including saved-report re-runs. In the offline eval the adversarial set is refused 100%, and the guard earns it: the fake model writes the harmful SQL (decision 104). On the live fine-tuned model 68.6% of adversarial asks pass (gate 100%), with 0 PHI or tenant leaks (decision 192) ([docs/guardrails.md](docs/guardrails.md)) | Same |
| Accuracy targets | Execution ≥ 85%, plan ≥ 90%, pipeline success ≥ 98% | Eval runner and gate with those thresholds, in CI and nightly (`llm-ci.yml`). The live fine-tuned model scored 65.9% execution and 50% plan accuracy in its gate run (decision 192); the base model scored 50% | Gate built; target not met yet |
| Answer and report | Table, chart and narrative; ≥ 10 report types | Streamlit app on NSH's design concept: SQL, composed report, summary checked against the numbers, CSV/Excel export, trust panel; 12 report types, the MLR report first ([docs/app.md](docs/app.md)) | Same |
| Saved and scheduled reports | Postgres; replaces the weekly KPI email | Saved reports keep their SQL and re-run through the guard; schedules are emailed. Firestore and Cloud Scheduler on GCP, JSON files locally | Same feature, Firestore instead of Postgres |
| Answer cache | Redis | An in-process cache keyed by question, role, client scope, engine and data version ([docs/api.md](docs/api.md)) | Simpler |
| Login, roles, audit | OIDC identity provider, server-side RBAC, audit log | Roles and client scope mapped on the server, audit line per request; Cloud Run IAM in front of the API. Identity-Aware Proxy is supported in code (`api.trust_iap_header`) but deferred (decision 174) | Partly: IAP deferred |
| Hosting | AWS ECS or GCP Cloud Run | GCP Cloud Run: infrastructure as code, deploys with smoke tests and automatic rollback, scale to zero, a $50 budget alert ([docs/deployment.md](docs/deployment.md)). The LLM service `arp-llm` runs on CPU (the Cloud Run GPU quota was denied) and the live API is switched to it. The Streamlit app runs as the private service `arp-ui` from the API's image (decision 191); `deploy/demo_day.sh` keeps the three services warm for a demo | Same provider; CPU instead of GPU |
| Monitoring and retraining | CI/CD with an eval gate, monitoring, cost tracking | GitHub Actions for lint, tests, eval, deploy, and daily monitor-and-retrain; Cloud Monitoring dashboard and alerts; runbooks ([docs/monitoring.md](docs/monitoring.md), [docs/runbooks.md](docs/runbooks.md)) | Same |
| Model training | "ARP does not train a model" | LLM fine-tuning (LoRA on a Vertex AI Spot T4, MLflow tracking, selection against the untuned model), with one fine-tuned model live, and an LLM fairness gate, which that model passed ([docs/finetuning.md](docs/finetuning.md), [docs/llm_fairness.md](docs/llm_fairness.md)) | Extended on purpose (course change) |
| Predictive risk scoring | Out of scope (future work) | The phase-2 denial model in the product: `swipe_risk` view, `/predict`, drift monitoring, guarded retraining ([docs/scoring.md](docs/scoring.md), [docs/retraining.md](docs/retraining.md)) | Pulled forward on purpose |
| Portal | React portal (future work) | Not built; the Streamlit app instead | Future work, as scoped |
| Synthetic data | Referentially consistent data at NSH's scale (~605 clients, 36 months, commissions) | Release `data-v2.0`: 36 months, commissions, `clientType`; `small` (60 clients) for CI and `full` (605 clients) ([section 2](#2-dataset)) | Same |

### Data pipeline (milestone 1)

Phase 1 built the dataset and everything needed to trust it. It still feeds every later stage:

| Requirement | How this repo covers it |
|---|---|
| Data acquisition | Seeded generator publishes a versioned dataset as a GitHub Release asset; `download.py` fetches it, verifies SHA-256, and falls back to local generation offline |
| Data preprocessing | Current-version extraction, money/date normalization, test-org exclusions, PHI minimization, flat Parquet tables (10 with `data-v2.0`) |
| Test modules | `pytest` unit, schema, contract and DAG tests for every module; GitHub Actions CI with an 80% coverage gate |
| Airflow DAG | `nsh_data_pipeline` DAG in Docker Compose (Airflow 2.10.5, LocalExecutor, Postgres) |
| Data versioning | `dvc.yaml` stages mirror the DAG; `dvc.lock` committed; `dvc_version` task in the DAG |
| Tracking & logging | Per-module loggers streamed into Airflow task logs; `reports/run_summary.json` per run |
| Schema & statistics | pandera schemas (raw light / processed strict), per-table stats JSON, drift vs a committed baseline |
| Anomaly detection & alerts | 11 rule-based checks for the data contract's known hazards; Slack / email alert on failure |
| Bias detection | Data slicing with Fairlearn `MetricFrame`, significance-tested flags, reweighing mitigation |
| Pipeline flow optimization | Stats, anomalies and bias run in parallel; toggle with `NSH_PARALLEL_REPORTS` for a before/after Gantt |
| Code structure | scikit-learn-style `src/` package, `tests/` mirrors `src/`, `pyproject.toml`, ruff |

**Phases.** Sections 2–16 cover the phase-1 data pipeline. Sections 18–22 cover the phase-2 denial-model experiment.
Section 23 and the docs linked above cover the final phase.

---

## 2. Dataset

### Data card

| | |
|---|---|
| Source | Generated by `src/nsh_pipeline/generate/` (generator 2.0) following the NSH data contract (`01-data-contract-package.md`) |
| Published copy | GitHub Release [`data-v2.0`](https://github.com/jaira26/nsh-data-pipeline/releases/tag/data-v2.0): `nsh-raw-small-v2.0.tar.gz` (used by `params.yaml` and CI) and `nsh-raw-full-v2.0.tar.gz` |
| Checksum | SHA-256 `11cabcaac4433f9b6785edc46be14dc828c8aa588db48b9d8dc2e8a0b5c4b3f2` for the small archive (in `params.yaml → dataset`) |
| Seed / as-of date | `seed: 42`, `reference_date: 2025-06-15` (no "today" anywhere, so runs are reproducible) |
| History | 36 months, 2022-07-01 → 2025-06-15 (`params.yaml → history_months: 36`); no claim is created or closed after the as-of date |
| Scales | `small` (default; 60 clients, CI and grading) and `full` (605 clients, the real book size), each plus the 2 non-client orgs |
| New in v2.0 | A `commissions` collection (carrier commission, broker fees, retro adjustments) and `employer.clientType` (Self-Funded / Level-Funded / Fully Insured) |
| Earlier releases | `data-v1.0` (phase 1: Jan 1 → as-of date, random denials) and `data-v1.1` (phase 2: denials driven by documented causes, section 21). Leaving `history_months` unset still reproduces `data-v1.1` byte for byte |
| Format | JSON Lines, one file per MongoDB collection, field names exactly as the contract (misspellings included) |
| PHI | All fake (Faker), but SSN, DOB, names and addresses are still treated as sensitive: masked or dropped in preprocessing, and `assert_no_phi` blocks any leak |
| Determinism | Same seed → byte-identical files (tested) |

### Collections (`data/raw/`, `small` scale, `data-v2.0`)

| File | One record is | Rows |
|---|---|---|
| `applications.jsonl` | a client employer (+ the 2 non-client orgs NS Demo and NSAI) | 62 |
| `people.jsonl` | a member, with `Names[]` / `Employment[]` / `Benefits[]` history arrays | 1,377 |
| `debit_card_status.jsonl` | a WEX card record (several per member) | 1,712 |
| `wex_claims.jsonl` | a debit-card swipe | 16,584 |
| `tickets.jsonl` | a support / substantiation ticket | 744 |
| `claims.jsonl` | a manual reimbursement claim | 241 |
| `bills.jsonl` | a client's monthly invoice | 1,914 |
| `reserves.jsonl` | a client's monthly claims-fund balance | 1,914 |
| `nse_transaction_daily_logs.jsonl` | a ledger transaction (integer cents) | 14,596 |
| `commissions.jsonl` | a commission line per bill and medical plan: carrier commission (AR), broker fee (AP) or a retro adjustment | 6,947 |
| `manifest.json` | seed, scale, history months, row count and SHA-256 per file, injected-issue answer key | 1 |

**Contract quirks reproduced on purpose:** money in three units (cents, numeric strings like `"1,250.75"`, plain
dollars); `M/D/YYYY`, `YYYY-MM` and ISO dates; history arrays with `Deleted` / `Active` flags; string `_id` on swipes;
misspelled fields `needsSubstantion` and `pariticpant_status`; mixed status casing; the two non-client orgs.

Full details, including the full-scale row counts: [docs/data_acquisition.md](docs/data_acquisition.md).

---

## 3. Architecture

```
 params.yaml ──► acquire_data ─► validate_raw ─► preprocess ─► validate_processed ─► build_features ─┬─► stats ─────┬─► dvc_version ─► run_summary
 (seed, scale,   download +       manifest +      10 Parquet     strict pandera                       ├─► anomalies ─┤    dvc commit      reports/
  thresholds)    SHA-256 check    raw schemas     tables         schemas                              └─► bias ──────┘    (+ dvc push)    run_summary.json
                 (fallback:                                                                             parallel
                  generate)
```

![DAG graph](docs/Graph.png)

| Task | What it does | Calls |
|---|---|---|
| `acquire_data` | Download the release archive, verify SHA-256, extract safely, verify every file against the manifest; generate from the seed if offline | `acquire.download.acquire_data` |
| `validate_raw` | Every raw file exists and matches the manifest; light raw schemas | `validation.run --step raw` |
| `preprocess` | Clean and flatten into 10 Parquet tables (9 before `data-v2.0`); row counts to XCom | `preprocess.run.run_preprocess` |
| `validate_processed` | Strict pandera schemas on the 10 tables (fail → stop + alert) | `validation.run --step schema` |
| `build_features` | Reporting tables into `data/features/` (see [limitations](#15-known-limitations)) | `features.run` |
| `stats` | Per-table statistics JSON and drift vs baseline | `validation.run --step stats` |
| `anomalies` | 11 hazard checks; critical findings fail the task and alert | `validation.run --step anomalies` |
| `bias` | Slice outcomes by client / member group, flag disparities, reweigh | `bias.slicing` |
| `dvc_version` | `dvc commit -f` every stage so `dvc.lock` matches the run; optional `dvc push` | `orchestration.versioning.dvc_version` |
| `run_summary` | Write `reports/run_summary.json` | `orchestration.summary` |

**One codebase, three runners.** Every stage is a plain Python function with a `python -m` CLI.
Airflow tasks and `dvc.yaml` stages call the same functions, and `pytest` tests them directly. The DAG file contains
**no business logic**: it only wires tasks together. CLI commands for the DAG are registered in one place,
`src/nsh_pipeline/orchestration/stages.py`.

### Data layers

| Folder | Contents | Format | Tracked by |
|---|---|---|---|
| `data/raw/` | Collection-shaped synthetic documents, quirks included | `.jsonl` | DVC |
| `data/processed/` | Clean, typed tables (one row per entity) | Parquet | DVC |
| `data/features/` | Reporting / aggregate tables | Parquet | DVC |
| `data/bias/` | `swipe_weights.parquet` (reweighing output) | Parquet | DVC |
| `reports/` | Stats, drift, anomaly, bias and run-summary reports | JSON / Markdown / PNG | DVC (`cache: false`) |
| `reports/baseline/` | Stats of the clean seed-42 run, the drift reference | JSON | git |

---

## 4. Repository structure

```
nsh-data-pipeline/
├── README.md                     # this file
├── pyproject.toml                # package metadata, ruff + pytest config
├── requirements.txt              # pinned versions CI installs
├── params.yaml                   # seed, scale, injection flags, dataset URL, validation + bias thresholds
├── params.injected.yaml          # params.yaml with injection on and validation in report mode
├── docker-compose.yaml           # Airflow webserver, scheduler, init, Postgres
├── Dockerfile                    # apache/airflow:2.10.5-python3.11 + this package + DVC
├── .env.example                  # Airflow user, parallel/DVC toggles, Slack/SMTP placeholders
├── dvc.yaml  dvc.lock  .dvc/     # DVC pipeline, output hashes, remote config
├── dags/
│   └── nsh_data_pipeline.py      # DAG wiring only
├── src/nsh_pipeline/
│   ├── config.py                 # loads params.yaml
│   ├── constants.py              # excluded org ids, contract enums
│   ├── generate/                 # clients, people, activity (swipes/tickets/claims), cards, finance, inject, run
│   ├── acquire/                  # download (fetch + verify + fallback), publish (tarball + manifest)
│   ├── preprocess/               # money, dates, people_current, exclusions, privacy, flatten, run
│   ├── validation/               # schemas/, stats, drift, anomalies, answer_key, enums, run
│   ├── bias/                     # slicing, metrics, mitigation (reweighing), report
│   ├── orchestration/            # stages registry, runner, versioning (DVC), summary + failure alert
│   └── utils/                    # io, keys (shared nswid), alerts (Slack / SMTP)
├── tests/                        # mirrors src/ one-to-one
│   ├── fixtures/                 # hand-made sample dataset with every quirk (no network needed)
│   ├── generate/ acquire/ preprocess/ validation/ bias/ orchestration/ utils/
│   └── conftest.py
├── docs/                         # per-stage docs, decisions, evidence reports, screenshots
├── reports/baseline/             # committed drift baseline
└── .github/workflows/ci.yml      # ruff + pytest with coverage gate
```

---

## 5. Prerequisites

| Route | Needs |
|---|---|
| Docker (full Airflow demo) | Docker Desktop with **≥ 4 GB RAM** allocated (Windows: WSL2 backend), Git |
| No Docker (DVC / CLI) | Python **3.11+**, Git |

Clone outside OneDrive / iCloud-synced folders; file syncing breaks Docker volume mounts and DVC's cache.

---

## 6. Reproduce step by step

### Option A: Airflow in Docker (the graded demo)

```bash
git clone https://github.com/jaira26/nsh-data-pipeline.git
cd nsh-data-pipeline
cp .env.example .env              # Linux: set AIRFLOW_UID to the output of `id -u`
mkdir -p logs/airflow             # PowerShell: mkdir logs\airflow
docker compose build              # first time ~5 min
docker compose up airflow-init    # wait for "exited with code 0"
docker compose up -d
docker compose ps                 # webserver + scheduler "healthy" after ~1 min
```

1. Open **http://localhost:8080** and log in as `airflow` / `airflow`.
2. Switch `nsh_data_pipeline` on and press **▶ Trigger DAG**.
3. Watch the **Grid** view; click a task square → **Logs** to see its output.
4. Outputs appear on your machine (the repo is mounted into the containers):
   `data/raw/`, `data/processed/`, `data/features/`, `reports/` and `reports/run_summary.json`.

Stop with `docker compose down` (add `-v` to wipe the Airflow database).

### Option B: No Docker (DVC)

```bash
git clone https://github.com/jaira26/nsh-data-pipeline.git
cd nsh-data-pipeline
python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt   # exact versions CI tests with
pip install -e ".[dev]"
dvc repro                         # runs every stage in dvc.yaml whose inputs changed
pytest --cov=nsh_pipeline         # run the test suite
```

No credentials are needed for either route: the dataset is a public release asset, and if the download fails the
same data is regenerated from the seed.

---

## 7. Pipeline stages

Every stage can be run alone from the repo root.

### 7.1 Data generation & acquisition (M1)

```bash
python -m nsh_pipeline.acquire.download --params params.yaml --out-dir data/raw   # download (or generate)
python -m nsh_pipeline.generate.run     --params params.yaml --out-dir data/raw   # generate directly
```

- **Generator**: builds collections in dependency order
  (`clients → members → swipes → tickets, claims, cards → bills → reserves → ledger`), so every foreign key resolves.
  Lognormal group sizes, 85% Active clients, 0.1% VIP, 5% POS declines, ~2.5% of card swipes needing substantiation
  (NSH's real rate is ~2.2%). Reserves roll forward (previous + billed − paid) and ledger cents equal swipe payments
  (tested).
- **Download**: retries with growing backoff and a timeout, verifies SHA-256 **before** unpacking, extracts safely
  (`filter="data"`, no path escapes), checks every file against `manifest.json`, and falls back to local generation
  on any failure.
- **Publish** a new version: `python -m nsh_pipeline.acquire.publish --raw-dir <dir> --out <archive>.tar.gz`, attach it
  to a `data-vX.Y` GitHub Release, and put its URL and SHA-256 in `params.yaml → dataset`.
- **Injected issues** (`inject_issues.enabled: true`): duplicate bill lines, cents-as-dollars amounts, orphan swipes,
  unparseable money, future service dates, status casing drift, and a denial skew in one state. They use a separate
  RNG (seed + 1), so only the injected records change, and every one is listed in `manifest.json → injected_issues`
  as an answer key.

Details: [docs/data_acquisition.md](docs/data_acquisition.md).

### 7.2 Preprocessing (M2)

```bash
python -m nsh_pipeline.preprocess.run --raw-dir data/raw --out-dir data/processed --as-of 2025-06-15
```

| Problem in the raw data | Handled by |
|---|---|
| Money in cents / numeric strings / dollars (a silent 100× error if guessed) | `money.py`: unit declared per field, NaN-safe parsing |
| Member data as history arrays | `people_current.py`: current = last entry not `Deleted` / not inactive, never index `[0]` |
| Dates as ISO, `M/D/YYYY`, `YYYY-MM` | `dates.py`: format declared per field, all UTC |
| NS Demo / NSAI are not clients | `exclusions.py`: flagged in `clients`, dropped elsewhere (by id **or** alias) |
| SSN, DOB, addresses | `privacy.py`: masked SSN, age band, raw PHI dropped, `assert_no_phi` before writing |
| Member join key `nswid` | `utils/keys.py`: one `make_nswid` shared by generator and preprocessing |

**Output: 10 Parquet tables** in `data/processed/`: `clients`, `members`, `member_benefits`, `swipes`, `claims`,
`tickets`, `bill_lines`, `reserves`, `ledger`, and `commissions` (from `data-v2.0`; v1.x data has no commissions, so
there are 9). Conventions: snake_case columns, money in `*_usd` float dollars, UTC
timestamps, string IDs, no raw SSN / full DOB / address. Derived fields: group-size bucket, 4-bucket employee status,
ticket `sla_breached` (40-hour SLA).

Details: [docs/preprocessing.md](docs/preprocessing.md).

### 7.3 Validation, statistics, anomalies & alerts (M3)

```bash
python -m nsh_pipeline.validation.run --step all      # or raw | schema | stats | anomalies
```

See [section 9](#9-schema-statistics-anomaly-detection--alerts) and [docs/validation.md](docs/validation.md).

### 7.4 Bias detection (M5)

```bash
python -m nsh_pipeline.bias.slicing --processed-dir data/processed --params params.yaml
```

See [section 10](#10-bias-detection-data-slicing) and [docs/bias.md](docs/bias.md).

### 7.5 Orchestration, versioning & run summary (M4)

The DAG, Docker setup, DVC stages and run summary. See sections [3](#3-architecture), [8](#8-data-versioning-dvc),
[11](#11-pipeline-flow-optimization), [12](#12-tracking--logging) and [docs/airflow_dvc.md](docs/airflow_dvc.md).

---

## 8. Data versioning (DVC)

- `dvc.yaml` declares each stage's command, dependencies, parameters and outputs: `acquire`, `preprocess`, `validate`,
  `bias` (and `features` once merged). `dvc.lock` records the hash of every output. Git tracks those two files; the
  data lives in the DVC cache and remote.
- After an Airflow run, the `dvc_version` task runs `dvc commit -f` for each stage so `dvc.lock` matches what Airflow
  produced. Commit `dvc.lock` afterwards.
- `dvc push` inside the container needs remote credentials, so it is off by default (`DVC_PUSH=false` in `.env`).
  Run `dvc push` on the host instead.
- **Remote:** `.dvc/config` points at the team's DagsHub storage,
  [dagshub.com/Kalpan1104/nsh-data-pipeline](https://dagshub.com/Kalpan1104/nsh-data-pipeline).
  Run `dvc repro` to rebuild everything from the seed and the public GitHub release (no account needed).
  `dvc pull` downloads the stored versions instead, but DagsHub answers `401 Unauthorized` without a login even
  though the repo is public: create a free DagsHub account and token first, then
  `dvc remote modify storage --local auth basic`, `... --local user <username>`, `... --local password <token>`
  (`--local` keeps the token in `.dvc/config.local`, which is never committed).

- **Getting an older version of the data back:**

```bash
  git checkout <commit>     # the commit whose data you want
  dvc checkout              # restores data/ to match that commit's dvc.lock
```

---

## 9. Schema, statistics, anomaly detection & alerts

### Schemas (pandera)

| Layer | Enforces |
|---|---|
| Raw (light) | Fields preprocessing reads are present; unique keys; money and dates stored as the contract says; the misspelled fields `needsSubstantion` / `pariticpant_status` present **and their correct spellings absent** (an upstream "fix" would otherwise make preprocessing silently read nothing) |
| Processed (strict) | Exactly the agreed columns in order (a leaked `ssn` column fails), dtypes, enums, nullability, value ranges, unique keys |
| Features | Plan §6.3 rules, e.g. `mlr ≥ 0`, `sub_rate_pct` in 0–100, one row per key |

### Statistics & drift

`reports/stats/<table>.json` holds, per column: kind, null count / rate, min / max / mean / std / median, date range,
and top-5 category shares. `reports/drift.json` compares them to the committed clean baseline in `reports/baseline/`.
Thresholds come from seed-to-seed noise (seeds 1–5 vs 42), not from the injected data: category share 2.0 pts,
numeric mean 20%, null rate 1.0 pt, row count 10%, and any schema change.

### Anomaly checks

| Check | Severity | Rule |
|---|---|---|
| `duplicate_bill_lines` | critical | a (`member_id`, `billing_month`) appears more than once (PMPM double-counting) |
| `money_unit_error` | critical | a money value > 100× its column median (clean data peaks at 69.5×) |
| `orphan_keys` | critical | a `member_id` / `client_id` null or not in its parent table (14 relations) |
| `excluded_org_leak` | critical | NS Demo / NSAI in any table other than `clients`, or unflagged there |
| `unparseable_money` | critical | a `*_usd` value missing after parsing (e.g. raw `'N/A'`) |
| `active_client_count` | warning | Active clients outside 70–100% of the scale's client count |
| `enum_violations` | warning | a value outside the contract's enum lists, including casing drift |
| `future_dates` | warning | service / creation date after the as-of date |
| `negative_amounts` | warning | negative money where it cannot be negative |
| `term_before_hire` | warning | termination before hire |
| `distribution_drift` | warning | any drift finding vs the baseline |

### Alerts

`utils/alerts.send_alert` posts to a **Slack** incoming webhook and/or **email** (SMTP). Credentials come only from
`.env` (`SLACK_WEBHOOK_URL`, `SMTP_*`, `ALERT_EMAIL_TO`, `ALERT_EMAIL_FROM`). With none set, the alert is logged as a
warning and the pipeline carries on, so graders are never blocked.

- `validation.mode: strict` (default): a schema failure or any critical anomaly fails the task; the DAG's
  `on_failure_callback` sends **one** alert carrying the failed checks and sample record ids.
- `validation.mode: report`: every report and alert is produced but the task never fails (used for injected runs so
  bias and versioning still run).

### Evidence: every injected issue is caught

The evidence below was produced in phase 1 on `data-v1.0`.

**Clean data:** raw passed, 9/9 processed tables passed, **0 critical**, 1 warning check (`future_dates` on 5 claims,
a known generator edge case where claims serviced just before the as-of date are created after it), drift `ok`.
On `data-v2.0` the clean run has **no warnings at all**, because generator 2.0 respects the as-of date
(`reports/anomalies.json`).

**Injected data** (`params.injected.yaml`), compared automatically against the generator's answer key in
`reports/injection_detection.json`:

| Injected issue | Caught by | Injected | Detected | Missed | False positives in that table |
|---|---|---|---|---|---|
| `duplicate_bill_lines` | `duplicate_bill_lines` (critical) | 5 | **5** | 0 | 0 |
| `cents_as_dollars` | `money_unit_error` (critical) | 5 | **5** | 0 | 0 |
| `orphan_swipes` | `orphan_keys` (critical) | 5 | **5** | 0 | 0 |
| `unparseable_money` | `unparseable_money` (critical) | 5 | **5** | 0 | 0 |
| `future_service_dates` | `future_dates` (warning) | 3 | **3** | 0 | 0 |
| `status_casing_drift` | `enum_violations` (warning) | 5 | **5** | 0 | 0 |
| `denial_skew` | bias slicing (section 10) | 219 | see §10 | | |

Drift also fires on the injected run: swipe **Denied share 5.38% → 9.94%** (+4.55 pts vs a 2.0 pt threshold).

Reproduce (~15 s):

```bash
python -m nsh_pipeline.generate.run --params params.injected.yaml --out-dir data/raw_injected
python -m nsh_pipeline.preprocess.run --raw-dir data/raw_injected --out-dir data/processed_injected --as-of 2025-06-15
python -m nsh_pipeline.validation.run --step all --params params.injected.yaml \
    --raw-dir data/raw_injected --processed-dir data/processed_injected --report-dir reports/injected
```

With no Slack or SMTP credentials in `.env`, the alert is logged instead of sent. This is the alert from the injected
run above (details trimmed):

```text
WARNING nsh_pipeline.utils.alerts: ALERT (no Slack/SMTP configured, logged only): NSH validation: 4 critical anomalies
Processed dir: data/processed_injected
As of: 2025-06-15
- duplicate_bill_lines: 5 (member_id, billing_month) keys billed more than once (5 extra rows)
- money_unit_error: 5 records have money above 100x the column median (cents read as dollars?)
- orphan_keys: 5 records have a null or unresolved member_id / client_id
- unparseable_money: 5 records have missing money after parsing (unparseable or empty in the raw data)

Details:
{
  "duplicate_bill_lines": ["bill_lines:b00000000000000000000060|2025-03-01", ...],
  "money_unit_error": ["swipes:WEX-001083", ...],
  "orphan_keys": ["swipes:WEX-000081", ...],
  "unparseable_money": ["swipes:WEX-002536", ...]
}
```

With `SLACK_WEBHOOK_URL` or the `SMTP_*` variables set, the same title and text go to Slack or email.

Full write-up: [docs/validation.md](docs/validation.md).

---

## 10. Bias detection (data slicing)

Swipes are joined to their client and member and compared across subgroups with Fairlearn's `MetricFrame`:

| Slice by | From |
|---|---|
| `state`, `group_size_bucket`, `client_status` | `clients` (NS Demo / NSAI removed) |
| `age_band`, `is_vip`, `coverage_tier`, `employee_status`, `gender` | `members` |

**Metrics per slice:** denial rate, substantiation rate, average paid per swipe.

**Flag rule** (all thresholds in `params.yaml → bias`): the slice is worse than overall by more than **10 pts**, or
by more than **1.5×** with a gap of at least **2 pts**, has **n ≥ 30** swipes (smaller slices are reported as "too small to judge"), and the gap is significant
(one-sided Fisher exact test, **Bonferroni-corrected** α = 0.01, since dozens of slices are tested at once). Flags
that only appear because their swipes sit inside a stronger flag are reported as proxies.

**Mitigation:** the strongest flag is mitigated by **reweighing**; weights are written to
`data/bias/swipe_weights.parquet` for use as `sample_weight` in any downstream model. The stage logs a warning per flag
and never fails the pipeline: bias is a finding to explain, not a broken run.

### Findings

| Data | Result |
|---|---|
| Clean, `data-v2.0` (current) | No slice flagged across 16,431 swipes (9.3% denied); `is_vip = True` is too small to judge (29 swipes) ([report](reports/bias_report.md)) |
| Clean, `data-v1.0` (phase 1) | No slice flagged; no reweighing needed ([report](docs/bias/clean/bias_report.md)) |
| Injected, `data-v1.0` (phase 1) | Only **state = CA** flagged: **30.1% denied vs 5.3%** elsewhere, matching the planted `denial_skew`; reweighing closes the 27.6-pt gap ([report](docs/bias/injected/bias_report.md)) |

![Denial rate by state, injected data](docs/bias/injected/bias/denial_rate_by_state.png)

**Robustness (`data-v1.0`):** across 30 seeds the planted state was found 30/30 times with no other unexplained flag; clean data
gave 1 chance flag in 30 runs.

**Interpretation & limits:** on clean data, slices are balanced by construction because the generator draws outcomes
independently of group. In real NSH data a flagged state or group-size bucket would need a business explanation
(plan design, merchant mix) before being called bias. Other mitigations available: stratified generation and
minimum-n reporting rules.

Outputs: `reports/bias_report.md`, `reports/bias/slices.csv`, `reports/bias/*.png`. Details: [docs/bias.md](docs/bias.md).

---

## 11. Pipeline flow optimization

`stats`, `anomalies` and `bias` only depend on the processed / feature tables, not on each other, so they run **in
parallel** after `build_features` (`AIRFLOW__CORE__PARALLELISM=8`, LocalExecutor).

| Before (sequential) | After (parallel) |
|---|---|
| ![Gantt before](docs/Before.png) | ![Gantt after](docs/After.png) |

To reproduce: set `NSH_PARALLEL_REPORTS=false` in `.env`, `docker compose up -d`, trigger the DAG and open **Gantt**
(before). Set it back to `true`, restart, and trigger again (after). Take screenshots from a second run: the first M3
task after a container start spends ~70 s on cold imports, ~2 s afterwards.

**Bottleneck notes:**
- On a cold start the longest bar is `acquire_data` (network download) and then the first validation task (imports).
- Running the three report stages side by side removes their summed duration from the critical path; the run now
  waits only for the slowest of the three.
- Further gains: cache the downloaded archive between runs, and let `dvc repro` skip stages whose inputs are
  unchanged.

---

## 12. Tracking & logging

- Every module logs through `logging.getLogger(__name__)`. Each CLI stage's output is streamed line by line into its
  Airflow task log; logs are kept under `logs/airflow/`.
- `reports/run_summary.json` is written at the end of every run: run id, git commit, dataset source (`download` or
  `generated`), row counts per table, anomaly counts by severity, each stage's status, task durations and the DVC
  result.
- Failures go through `on_failure_callback` → `notify_failure` → `send_alert`.

---

## 13. Testing & CI

```bash
pytest --cov=nsh_pipeline                  # whole suite, seconds, no network / Docker / Airflow
pytest tests/preprocess                    # one module
ruff check .                               # lint
```

| Level | What |
|---|---|
| Unit | Money and date parsing, current-version selection, `nswid`, masking, every anomaly rule, every slice metric |
| Schema | pandera schemas accept the good fixture and reject each kind of broken frame with the right message |
| Reproducibility | Same seed → identical raw output hashes; committed drift baseline regenerated and compared |
| Integrity | Every foreign key resolves; reserves roll forward; ledger equals swipe payments |
| Answer key | Validation catches every injected issue; bias flags exactly the planted state and nothing on clean data |
| Download | Checksum mismatch raises; offline fallback; safe extraction (uses `file://` URLs, no network) |
| DAG | DAG imports with no errors; expected task ids and edges; no cycles |
| Alerts | Slack and SMTP mocked; called on failure, never raise |

Tests run against the hand-made sample in `tests/fixtures/` (5 clients incl. NS Demo + NSAI, every quirk).

**CI** (`.github/workflows/ci.yml`) runs on every push to `main` and every PR, on Python 3.11 and 3.13: install from
pinned `requirements.txt`, `ruff check .`, then `pytest` with `--cov-fail-under=80`. Module coverage is 98–100% on
`preprocess/`, `validation/` and `utils/alerts.py`.

---

## 14. Design decisions

The synthetic setting means nobody at NSH can confirm these, so each is a documented default, kept in one place in
the code and covered by tests. Highlights:

| Decision | Why |
|---|---|
| Fixed `reference_date`, never "today" | Reproducible runs |
| Date formats and money units declared per field, never guessed | Avoids 3/7 vs 7/3 and silent 100× errors |
| Bill lines are **not** deduplicated in preprocessing | PMPM double-counting must stay visible for validation to catch |
| Excluded orgs matched by id **or** alias | Contract names both |
| Ticket SLA = 40 wall-clock hours | Contract gives 40 h without an hour type |
| Download falls back to local generation | Pipeline never depends on the network |
| Injected issues off by default, separate RNG | Clean default pipeline; enabling changes only injected records |
| Money-unit threshold 100× (not the plan's 50×) | Clean data reaches 69.5×; 50× would raise false alarms every run |
| `unparseable_money` is critical | A NaN is silently skipped by `sum()`: same hazard class as a unit error |
| Bias flags need significance after Bonferroni | Dozens of slices tested; avoids chance flags |

Full list: [docs/decisions.md](docs/decisions.md).

---

## 15. Known limitations

- **Feature tables:** the Airflow `build_features` task still points at `nsh_pipeline.features.run`, which was never
  merged, so the task logs "not merged yet" and succeeds (the `dvc.yaml` stage is commented out). The four planned
  tables (`book_of_business`, `pmpm_monthly`, `substantiation_rate`, `claims_aging`; plan §6.3) are built instead as
  governed views in the DuckDB warehouse ([docs/semantic_layer.md](docs/semantic_layer.md)). The feature schemas are
  written but not exercised on Parquet feature tables.
- `clients.client_type` is filled from `data-v2.0` on (Self-Funded / Level-Funded / Fully Insured), but it is not a
  bias slice yet: `params.yaml → bias.slices` still leaves it out.
- The default DVC remote is the team's storage; use `dvc repro` or set your own remote (section 8).
- All data is synthetic. Bias findings describe the generator, not real NSH members.

---

## 16. Troubleshooting

| Symptom | Fix |
|---|---|
| `env file .env not found` | `cp .env.example .env` |
| DAG missing from the UI | `docker compose exec airflow-scheduler airflow dags list-import-errors` |
| Webserver restarts in a loop | Give Docker ≥ 4 GB RAM |
| `PermissionError` on `logs/` or `data/` (Linux) | Set `AIRFLOW_UID` to `id -u` in `.env`, then `docker compose down && docker compose up -d` |
| Port 8080 in use | Change `"8080:8080"` to `"8081:8080"` in `docker-compose.yaml` and open localhost:8081 |
| Windows: volume or line-ending errors | Clone outside OneDrive; use the WSL2 backend; `git config core.autocrlf input` before cloning |
| `pip` conflict during `docker compose build` | Pin the conflicting package to a version Airflow 2.10.5 allows |
| `dvc_version` reports `skipped` | DVC not initialised or not installed in the image; `dvc repro` on the host still works |
| `anomalies` task failed | Expected in strict mode on injected data: open `reports/anomalies.md` for the failing checks |
| Run one DAG in the terminal | `docker compose exec airflow-scheduler airflow dags test nsh_data_pipeline` |

---

## 17. Team contributions

| Role | Member | Owns |
|---|---|---|
| Data generation & acquisition | Jairaghavendra Sridhar ([@jaira26](https://github.com/jaira26)) | `generate/`, `acquire/`, dataset release, test fixture |
| Preprocessing | Jairaghavendra Sridhar ([@jaira26](https://github.com/jaira26)) | `preprocess/` |
| Training data (phase 2) | Jairaghavendra Sridhar ([@jaira26](https://github.com/jaira26)) | `modeling/{dataset,features,split,build}.py`, release `data-v1.1`, `denial_model`, training sample fixture |
| Data, warehouse & semantic layer (final phase) | Jairaghavendra Sridhar ([@jaira26](https://github.com/jaira26)) | Generator 2.0 and release `data-v2.0` (36 months, commissions, `clientType`), `semantic/` (DuckDB warehouse, golden answers, fine-tuning pairs), `semantic_layer/` (governed views incl. `swipe_risk`, glossary), `evals/golden_source.yaml` (218 golden questions), `stream/` (monthly data feed) |
| Validation, statistics, anomalies & alerts | Raj Mehta ([@rtm2191](https://github.com/rtm2191)) | `validation/`, `utils/alerts.py` |
| Model validation & sensitivity analysis (phase 2) | Raj Mehta ([@rtm2191](https://github.com/rtm2191)) | `modeling/{evaluate,sensitivity,validation_plots}.py`, validation gate, SHAP, hyperparameter sensitivity |
| Guardrails, LLM validation & monitoring (final phase) | Raj Mehta ([@rtm2191](https://github.com/rtm2191)) | `guard/` (SQL validator, tenant filter, PHI and result checks), `evals/` (eval runner, gate, sensitivity, `adversarial.jsonl`), `monitoring/` (LLM and denial-model drift, `decision.json`) |
| Orchestration, versioning & infrastructure | Kalpan Shah ([@Kalpan1104](https://github.com/Kalpan1104)) | `dags/`, Docker, `dvc.yaml`, `orchestration/` |
| Model training, tuning, selection & MLflow (phase 2) | Kalpan Shah ([@Kalpan1104](https://github.com/Kalpan1104)) | `modeling/{candidates,tune,train,select,tracking,artifacts,charts}.py`, MLflow server |
| Text-to-SQL engine, fine-tuning, scoring & retraining (final phase) | Kalpan Shah ([@Kalpan1104](https://github.com/Kalpan1104)) | `nl2sql/` (engine, prompt, trace), `finetune/` (LoRA fine-tuning on a Vertex AI Spot T4, selection, GGUF export; LLM choice; the live fine-tuned model), `scoring/` (`swipe_risk` scores), `retraining/` (denial-model loop), DVC rerun on `data-v2.0` |
| Testing framework, bias & documentation | Het Prajapati ([@Het415](https://github.com/Het415)), Hiral Hitesh Rana ([@HiralR2931](https://github.com/HiralR2931)) | `tests/` setup, CI, `bias/`, README, `docs/` |
| Model bias, mitigation & fairness-aware selection (phase 2) | Het Prajapati ([@Het415](https://github.com/Het415)) | `modeling/{fairness,fairness_metrics,fairness_mitigation,fairness_report}.py`, `model_bias` stage, `bias.json` |
| Ask API, reporting app & LLM fairness (final phase) | Het Prajapati ([@Het415](https://github.com/Het415)) | `api/` (`/ask`, `/predict`, `/reports`, `/feedback`, `/catalog`, `/metrics`, audit log, cache), `ui/` and `.streamlit/` (Streamlit app on NSH's design concept, saved and scheduled reports), `fairness/` (`llm_fairness` stage), README |
| Model registry, rollback, CI/CD, Docker & alerts (phase 2) | Hiral Hitesh Rana ([@HiralR2931](https://github.com/HiralR2931)) | `registry/`, `register` stage, `Dockerfile.train`, `.github/workflows/train.yml`, GCP Artifact Registry |
| Cloud deployment, CD, observability & workflows (phase 3 and final phase) | Hiral Hitesh Rana ([@HiralR2931](https://github.com/HiralR2931)) | `deploy/` and `src/nsh_pipeline/deploy/` (Cloud Run, IaC, smoke tests, rollback, the app service `arp-ui`, the demo-day script), `Dockerfile.serve`, `Dockerfile.llm` (`arp-llm`), `docker-compose.llm.yaml`, `.github/workflows/{deploy,llm-ci,llm-deploy,finetune,monitor-and-retrain}.yml`, `registry/llm.py` (LLM registry), `retraining/llm_guards.py`, Firestore, scheduled-reports job, Vertex AI setup, dashboard and alerts, runbooks |

---

## Phase 2: denial-model experiment

Phase 2 of the course asked for model development. The scoping plan has no model to train ("ARP does not train a
model"; predictive scoring is future work), so phase 2 was an **experiment**: can we predict whether a debit-card
swipe will be denied? Sections 18–22 record that experiment as it ran on release `data-v1.1` (Jan–Jun 2025, small
scale): training data, training and selection, validation, bias, and the registry. ARP's main model is the
text-to-SQL LLM (section 1).

The experiment's pipeline was solid, so the final phase pulled the model forward from future work into the product
as the denial-risk feature:

| | Phase-2 experiment (sections 18–22) | Product feature (final phase) |
|---|---|---|
| Data | `data-v1.1`, 2025 only: train Jan–Apr, validation May, test June 1–15 | `data-v2.0`, 36 months: train Jul 2022 – Feb 2025, validation Mar 2025, test Apr 1 – Jun 15 2025 ([docs/training_data.md](docs/training_data.md)) |
| Selected model | Logistic regression, reweighed on `state` after the bias audit; test PR-AUC 0.325 | Logistic regression in the latest `data-v2.0` run (`reports/model/bias.json`), no slice flagged so no mitigation; test PR-AUC 0.246 (2.4× chance, the 10.0% denial rate), ROC-AUC 0.72, recall 0.56 at threshold 0.549 |
| Where it goes | `models/best`, the reports, and the registry (section 22) | The registry's production version scores every swipe into `swipe_risk` ([docs/scoring.md](docs/scoring.md)), serves `/predict` for internal staff ([docs/api.md](docs/api.md)), and is baked into the Cloud Run image ([docs/deployment.md](docs/deployment.md)) |
| Kept current by | Re-running `dvc repro` by hand | Monthly drift and decay monitoring ([docs/monitoring.md](docs/monitoring.md)) → guarded retraining, promoted only if better → re-score and redeploy ([docs/retraining.md](docs/retraining.md)) |

Every `dvc repro` regenerates the charts under `reports/model/`, so since the data-v2.0 rerun
([#49](https://github.com/jaira26/nsh-data-pipeline/pull/49)) they show the product model. The tables in
sections 18–21 are the `data-v1.1` experiment. The clean-data bias charts from the experiment are kept in
`docs/model_bias/clean/` (decision 201).

## 18. Model training, tuning & selection (phase-2 experiment)

Owner: Kalpan Shah · Guidelines §2.2, §3, §4, §8.3 · Details: [docs/model_training.md](docs/model_training.md)

**Task:** predict whether a card swipe will be **denied** (binary; `denied = 1`), trained on the
time-based splits of release `data-v1.1` (train Jan–Apr, validation May, test June).
**Primary metric:** PR-AUC, because denials are a minority class (~13% of validation swipes).

### How to run

```bash
# optional: MLflow tracking server in Docker (UI on http://localhost:5001; 5000 is taken by macOS AirPlay)
docker compose -f docker-compose.mlflow.yaml up -d --build
export MLFLOW_TRACKING_URI=http://localhost:5001   # unset = local sqlite:///mlflow.db

dvc repro train          # or: python -m nsh_pipeline.modeling.train --data-dir data/training --params params.yaml
```

One command tunes, trains, scores and selects:

```
train split ──► Optuna TPE search (25 trials, stratified 5-fold CV, PR-AUC) ──► best params per model
            └─► refit on the whole train split ──► score on validation ──► models/candidates/<name>/
3 candidates ──► best validation PR-AUC ──► models/best/  (+ charts, candidates.json, MLflow)
```

The test split is never used here; it is kept for hold-out validation (step 3).

### Candidates and search space

All three are scikit-learn Pipelines with the same preprocessing (median impute + scale numerics,
one-hot categoricals) and class weights for the imbalance. Search spaces live in `params.yaml → model.search_space`.

| Model | Tuned hyperparameters |
|---|---|
| Logistic regression | `C` (0.001–100, log), `l1_ratio` (0–1) |
| Random forest | `n_estimators` (100–500), `max_depth` (3–20), `min_samples_leaf` (1–30), `max_features` |
| LightGBM | `n_estimators`, `learning_rate` (log), `num_leaves`, `min_child_samples`, `subsample`, `colsample_bytree`, `reg_lambda` (log) |

### Results (data-v1.1, small scale, validation split)

| Model | CV PR-AUC (train) | **Val PR-AUC** | Val ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| **Logistic regression ★ selected** | 0.191 | **0.225** | 0.665 | 0.213 | 0.584 | 0.312 |
| Random forest | 0.224 | 0.215 | 0.678 | 0.231 | 0.606 | 0.335 |
| LightGBM | 0.222 | 0.208 | 0.674 | 0.231 | 0.591 | 0.332 |

Random guessing scores a PR-AUC equal to the denial rate (0.131), so every model learns a real signal
(≈1.7× better). Precision / recall / F1 are at each model's best-F1 threshold on validation; the official
decision threshold is set in the validation step. The three families are close: the signal in the
synthetic data is mostly linear, so the simplest model wins on validation.

The three charts below are regenerated by `dvc repro train` and now show the `data-v2.0` run, not the table above.

![Model comparison](reports/model/training/model_comparison.png)

![Confusion matrices](reports/model/training/confusion_matrices.png)

![Precision-recall curves](reports/model/training/pr_curves.png)

### Experiment tracking (MLflow)

Experiment `nsh-denial-model`. Each training command logs one `train-and-select` run with a child run per
candidate and a grandchild run per Optuna trial (79 runs: 1 + 3 + 3 × 25). Every run is tagged with
`data_version` and `git_sha`; candidates log their parameters, CV and validation metrics, the tuning table
and the fitted model.

| | |
|---|---|
| Runs: selection → candidates → tuning trials | ![MLflow runs](docs/model_training/mlflow_runs.png) |
| Candidates compared side by side | ![MLflow compare](docs/model_training/mlflow_compare.png) |
| Selected run: params, metrics, `data_version` / `git_sha` tags | ![MLflow run detail](docs/model_training/mlflow_run_detail.png) |
| Charts logged as run artifacts | ![MLflow artifacts](docs/model_training/mlflow_artifacts.png) |
| Hyperparameter search (parallel coordinates) | ![MLflow tuning](docs/model_training/mlflow_tuning.png) |
| Candidate metrics side by side | ![MLflow compare metrics](docs/model_training/mlflow_compare_metrics.png) |

### Outputs (model contract)

```
models/candidates/<model_name>/model.joblib + metadata.json   # every candidate (DVC, not Git)
models/best/model.joblib + metadata.json                      # selected model (DVC, not Git)
reports/model/training/candidates.json                        # ranking, params, metrics, MLflow run ids
reports/model/training/trials/<model>.csv                     # every tuning trial (sensitivity analysis)
```

```python
from nsh_pipeline.modeling.artifacts import load_model
from nsh_pipeline.modeling.dataset import FEATURE_COLUMNS, load_split

model, metadata = load_model("models/best")
scores = model.predict_proba(load_split("test")[FEATURE_COLUMNS])[:, 1]
```

Tests: `pytest tests/modeling` (offline, on the sample fixture). Modelling decisions: rows 27–34 in
[docs/decisions.md](docs/decisions.md).

## 19. Validation & sensitivity analysis (phase-2 experiment)

Owner: Raj Mehta · Guidelines §2.3, §5, §7.2, §8.4 · Details: [docs/model_validation.md](docs/model_validation.md)

`models/best` is measured once on the **test split** (June, never used for training, tuning, selection or the
threshold). The decision threshold is chosen on the **validation split** (best F1 by default). A **gate** blocks weak
models: when any minimum in `params.yaml → model_validation` is missed, the report is still written and the
command exits 1, so `dvc repro` and CI stop.

### How to run

```bash
dvc repro validate_model sensitivity     # after build_training_set and train; or directly:

python -m nsh_pipeline.modeling.evaluate --params params.yaml --model-dir models/best \
    --data-dir data/training --out-dir reports/model
python -m nsh_pipeline.modeling.sensitivity --params params.yaml --model-dir models/best \
    --data-dir data/training --out-dir reports/model/sensitivity
```

Both log a run to MLflow experiment `nsh-denial-model` (tagged `data_version`, `git_sha`); add `--no-mlflow` to skip.

### Outputs

| File | Contents |
|---|---|
| `reports/model/validation.json` | `roc_auc`, `pr_auc`, `precision`, `recall`, `f1`, `threshold`, `confusion_matrix`, `passed` (+ gate details) |
| `reports/model/validation/*.png` | ROC curve, PR curve, confusion matrix, precision/recall vs threshold |
| `reports/model/sensitivity/` | SHAP beeswarm + mean-\|SHAP\| bar, 3 waterfall plots (TP / FP / FN), `top_features.json` with the signal check, hyperparameter sensitivity plots + `hyperparameter_importance.json` |

### Gate (test split)

PR-AUC ≥ 0.20 · PR-AUC ≥ 1.5× the denial rate · ROC-AUC ≥ 0.65 · recall ≥ 0.40. On data-v1.1 (small scale), the
selected logistic regression scores ROC-AUC 0.71, PR-AUC 0.35 (2.7× chance) and recall 0.69 → **passed**. Why the
bar is not the card's 0.75 target: see [docs/model_validation.md](docs/model_validation.md#validation-gate).

SHAP confirms the learned drivers: prior denials, amount, service category and tenure rank 1–4. Regularisation
strength dominates tuning in all three model families (`C`, `min_samples_leaf`, `learning_rate`).

Tests: `pytest tests/modeling/test_evaluate.py tests/modeling/test_sensitivity.py` (offline, synthetic fixtures,
throwaway MLflow store). Decisions: rows 35–40 in [docs/decisions.md](docs/decisions.md).

## 20. Model bias & fairness-aware selection (phase-2 experiment)

Owner: Het Prajapati · Guidelines §2.4–2.5, §6, §8.5–8.6 · Details: [docs/model_bias.md](docs/model_bias.md)

Every candidate from training is audited per slice (`state`, `group_size_bucket`, `age_band`, `coverage_tier`,
`is_vip`) with Fairlearn's `MetricFrame`. A group is **flagged** when its **false-positive rate** (approved swipes
predicted as denials) or **recall** (denials caught) is more than **20 points worse than overall**, the group has at
least 30 rows for that metric, and a one-sided Fisher exact test is significant after Bonferroni correction. Selection
rate and precision are reported, not gated. A candidate that fails is **reweighed** on the flagged slice and refit;
the **final model is the best validation PR-AUC candidate that passes the gate on validation**, confirmed on test.

```bash
dvc repro model_bias     # or: python -m nsh_pipeline.modeling.fairness --params params.yaml --data-dir data/training --models-dir models --out-dir reports/model
```

### Results (small scale)

| Data | Flagged | Mitigation | Selected | Test PR-AUC | Test gate |
|---|---|---|---|---|---|
| Clean, `data-v1.1` | training's pick, `logistic_regression`: **Washington FPR 63% vs 33%** overall (a state effect learned from few clients; the data has none) | reweighing on `state` | `logistic_regression_reweighed` | 0.325 (was 0.351) | passed |
| Injected `denial_skew`, `data-v1.1` | **all 3 candidates on California** (FPR 85–99% vs 15–26%) and Oregon recall | reweighing on `state` | `random_forest_reweighed` | 0.289 (was 0.357) | passed |
| Clean, `data-v2.0` (the product model) | none | not needed | `logistic_regression` | 0.246 | passed |

The planted skew is caught by every candidate and removed by reweighing; the price is ranking quality (PR-AUC) and,
on injected data, a higher false-positive rate for everyone. Trade-offs, the 20-point calibration and the full
tables are in [docs/model_bias.md](docs/model_bias.md); the injected-data report is in
[docs/model_bias/injected/](docs/model_bias/injected/bias_report.md).

The charts are from the `data-v1.1` experiment; `reports/model/bias/` holds the current `data-v2.0` ones.

![Fairness against performance](docs/model_bias/clean/fairness_vs_performance.png)

![Selected model by state: selection rate, FPR, recall and precision per group](docs/model_bias/clean/slices_state.png)

![Logistic regression by state, before and after reweighing](docs/model_bias/clean/mitigation_logistic_regression_reweighed.png)

![Planted skew: random forest by state, before and after reweighing](docs/model_bias/injected/mitigation_random_forest_reweighed.png)

### Outputs

```
reports/model/bias.json                       # selected_model, selected_model_dir, passed, mitigation_applied,
                                              # per_slice_metrics, max_disparity, every candidate's gate result
reports/model/bias/                           # bias_report.md, slice_metrics.csv, per-slice + trade-off charts
models_mitigated/candidates/<name>_reweighed/ # mitigated models, same contract as models/ (DVC, not Git)
```

MLflow (experiment `nsh-denial-model`): one `model-bias` run with the gate settings, every candidate's gate metrics
and the report files, plus a nested run per mitigated candidate with its params, metrics and fitted model.

| | |
|---|---|
| `model-bias` run: tags, gate metrics per candidate, gate settings | ![MLflow model-bias run](docs/model_bias/mlflow_bias_run.png) |
| Selected mitigated model: nested run with params, metrics and the logged model | ![MLflow mitigated run](docs/model_bias/mlflow_mitigated_run.png) |

The registry should deploy `bias.json → selected_model_dir` only when `bias.json → passed` is true. The stage exits 1
when no candidate is fair enough, so `dvc repro` and CI stop before registration. Tests: `pytest
tests/modeling/test_fairness.py tests/modeling/test_fairness_metrics.py`. Decisions: rows 41–49 in
[docs/decisions.md](docs/decisions.md).

---

## 21. Training data (phase-2 experiment)

Owner: Jairaghavendra Sridhar · Guidelines §2.1, §8.2 · Details: [docs/training_data.md](docs/training_data.md)

The first phase-2 stage: it turns the processed tables into the model's training set. One row per **decided** card
swipe, label `denied` (1 = Denied, 0 = Approved or Partial; Pended swipes have no decision and are excluded),
12 features, split by date. Sections 18–20 train, validate and audit models on these splits.

```bash
dvc repro build_training_set     # acquire → preprocess → build_training_set
# or: python -m nsh_pipeline.modeling.build --processed-dir data/processed --raw-dir data/raw --params params.yaml
```

Splits of the `data-v1.1` experiment (the `data-v2.0` splits are in [docs/training_data.md](docs/training_data.md)):

| Split | Dates | Rows | Denied |
|---|---|---|---|
| train | Jan 1 – Apr 30 | 2,963 | 9.2% |
| validation | May | 1,044 | 13.1% |
| test | Jun 1 – 15 | 700 | 13.0% |

The denial rate rises over the year because recent denials compound; validation and test behave alike, so a threshold
tuned on May transfers to June.

- **Learnable signal (release `data-v1.1`):** in `data-v1.0` denials were random (a flat ~5%). The generator now sets
  each swipe's denial chance from documented causes in `params.yaml → denial_model`: higher amounts, Dental and Vision,
  high-deductible plans, new members (< 180 days), recent denials and manual claims raise it; Drugs & Medicine lowers
  it. **State, age, gender and VIP have no effect**, so any group difference a model shows in clean data comes from the
  model, not the data; the only planted bias is `inject_issues.denial_skew`.
- **Features:** amount, plan deductible, tenure, denials in the previous 90 days, service month, service category,
  coverage tier, carrier, age band, group size, state, card vs manual. Slice columns for bias: state, group size,
  age band, coverage tier, VIP.
- **No leakage:** a time-based split (train on the past, judge on the latest unseen period); `prior_denials_90d`
  counts only denials on **earlier** dates; nothing recorded after the swipe (paid/denied amounts, tickets) is a
  feature.
- **Contract:** every model module imports the columns instead of typing them:
  `from nsh_pipeline.modeling.dataset import FEATURE_COLUMNS, LABEL_COLUMN, SLICE_COLUMNS, load_split`.
  Tests use the seeded sample in `tests/fixtures/training/` through the `training_sample_dir` fixture.

### Outputs

```
data/training/train.parquet · validation.parquet · test.parquet   # TRAINING_COLUMNS, DVC-tracked
data/training/dataset_card.json   # label rule, features, split dates, rows and denial rate per split,
                                  # source data: release, seed, generator version, injected issues (0)
```

Tests: `pytest tests/modeling/test_dataset_contract.py tests/modeling/test_training_sample.py
tests/modeling/test_features.py tests/modeling/test_split.py tests/modeling/test_build.py
tests/generate/test_denial_model.py`. Decisions: rows 21–26 in [docs/decisions.md](docs/decisions.md).

## 22. Model registry, rollback, CI/CD & alerts (phase 2)

Owner: Hiral. Full details: [docs/model_registry.md](docs/model_registry.md).

The last stage of the model pipeline (`dvc repro register`) decides whether the selected model may replace
production. It is **promoted only when all four checks pass**: the validation gate, the bias gate, the selected
model's test metrics against the minimums, and **beating production's PR-AUC with production re-scored on the same
test split**. Otherwise production is kept (an automatic rollback) and the reason is recorded.

| Piece | How |
|---|---|
| Registry | GCP Artifact Registry, generic repository `nsh-models`: package `nsh-denial-model` (one version per promoted model: model + manifest + validation and bias reports) and `nsh-denial-model-production` (the production pointer; newest version wins). `local` backend for local runs, tests and pull requests |
| Versions | `v<UTC time>-<commit>`, e.g. `v20261204-182504-fa01231`: they sort by time and point to the code |
| Manual rollback | `python -m nsh_pipeline.registry.rollback --previous --reason "..."` or `--to <version>` |
| CI/CD | `.github/workflows/train.yml` runs the whole pipeline in the `Dockerfile.train` image: pull requests against a local registry, `main` against GCP |
| Keyless login | Workload Identity Federation: GitHub's OIDC token is exchanged for short-lived credentials of `nsh-model-ci`, which may write to `nsh-models` only. No keys and no GitHub secrets |
| Alerts | Email on promotion, kept production, blocked gate and failure; the SMTP password and recipients live in GCP Secret Manager |

```bash
dvc repro register                                   # the whole model pipeline, ending in a push or a recorded rollback
python -m nsh_pipeline.registry.rollback --previous --reason "drift after release"
```

Runs: [Model pipeline workflow](https://github.com/jaira26/nsh-data-pipeline/actions/workflows/train.yml) (each run's summary shows the registry decision).

Tests: `pytest tests/registry`. Decisions: see the registry rows in [docs/decisions.md](docs/decisions.md).

## 23. Cloud deployment & continuous deployment (phase 3)

Owner: Hiral. Full details: [docs/deployment.md](docs/deployment.md).

The Ask API runs on **Cloud Run** (`arp-api`, us-east1, authenticated) with the registry's production denial model
**baked into the image**, so one image is one model version and rolling back a revision also rolls back the model.

| Piece | How |
|---|---|
| Infrastructure as code | `deploy/setup.sh`: Docker repository + image cleanup, runtime service account (Firestore only), least-privilege CI roles, the service, who may call it, a monthly budget alert, Vertex AI bucket + job identity, Firestore, the scheduled reports job. Idempotent; `DRY_RUN=1` |
| Saved reports & schedules | Firestore (`reports`, `feedback`) on Cloud Run; Cloud Scheduler starts the Cloud Run job `arp-reports` (`reports run-due`) every hour |
| Re-score before redeploy | the deploy re-scores every swipe (`swipe_risk`) with the production model before building the warehouse; the stage step refuses scores from another model |
| LLM CI + nightly eval | `.github/workflows/llm-ci.yml`: the text-to-SQL stack's lint + tests and the offline eval gate (validation + adversarial) on PRs, main and every night |
| Local LLM stack | `docker-compose.llm.yaml`: Ollama with a fine-tuned export (`LLM_MODEL_DIR`, registered as `nsh-sql`) or, without one, the base 1.5B + the serving image with `api.engine: nl2sql` |
| Monitor and retrain | `.github/workflows/monitor-and-retrain.yml`: daily monitoring of both models, guarded denial-model retraining → automatic redeploy, guarded LLM retrain (cooldown, weekly limit) on Vertex AI when a GPU is available (else deferred + email) |
| LLM service | `arp-llm`: Kalpan's fine-tuned Qwen2.5-Coder-1.5B (`nsh-sql`, `v20261207-004247-ceccbc2`, Q8_0, decision 192) in Ollama on Cloud Run, **CPU only**, private (ID tokens); `.github/workflows/llm-deploy.yml` → candidate → smoke → 100 % → rollback, then the API on `API_ENGINE=nl2sql` as a no-traffic revision, switched with `switch_api`; email **New LLM deployed** |
| LLM registry | `nsh-sql-model` in `nsh-models`; `.github/workflows/finetune.yml` registers a fine-tuned export (eval + fairness gates), promotes it only if not worse than production, then deploys it. Production today: `v20261207-004247-ceccbc2`, promoted by hand below the gate (decision 192) |
| Observability | Cloud Monitoring dashboard **NSH ARP: serving (arp-api)**, log-based metrics from the audit lines, deployments and quality events, 7 email alerts (errors, p95 > 20 s, deployments, reports job, accuracy drop, leaks, drift), each with a runbook in [docs/runbooks.md](docs/runbooks.md) |
| Deploy | `deploy/deploy.sh`: stage the production model → skip if already live → build and push → new revision with **no traffic** → smoke test `/health` (model version) and `/predict` → 100 % traffic → smoke test again → **automatic rollback** if it fails |
| Record | `reports/deploy/deployment.json` + `history.jsonl`, Cloud Logging (`arp-deployments`), an alert email on failure or rollback |
| Reporting app | `arp-ui`: Het's Streamlit app from the API's image, private (ID tokens; open with `gcloud run services proxy arp-ui`); `deploy/ui_deploy.sh` after every API deploy → candidate → smoke (**the app asks demo question 1**) → 100 % → rollback |
| Demo day | `deploy/demo_day.sh on`: min instances 1 on the API, LLM and app, warm-ups (the app every 5 minutes, each demo question every 10 in its own minute), the 7 demo answers cached, previous revisions tagged for a one-command rollback; `off` afterwards |
| CD | `.github/workflows/deploy.yml`: deploys when the model pipeline on `main` **promotes** a model, when serving code changes on `main`, or by hand; pull requests run lint and tests (label `deploy-test` for a full deploy from the branch). Keyless, like phase 2 |
| Cost | scale to zero, at most 3 instances, 10 newest images kept, 50 USD budget alert |

```bash
GCP_PROJECT_ID=nsh-capstone-hiral bash deploy/setup.sh     # infrastructure (once; safe to re-run)
GCP_PROJECT_ID=nsh-capstone-hiral bash deploy/deploy.sh    # deploy production by hand (CI does it automatically)
GCP_PROJECT_ID=nsh-capstone-hiral bash deploy/demo_day.sh on   # demo day (off afterwards)
curl -H "Authorization: Bearer $(gcloud auth print-identity-token)" \
  "$(gcloud run services describe arp-api --region us-east1 --format 'value(status.url)')/health"
```

Runs: [Deploy workflow](https://github.com/jaira26/nsh-data-pipeline/actions/workflows/deploy.yml); first full deploy from a branch: [run 47600617788](https://github.com/jaira26/nsh-data-pipeline/actions/runs/47600617788).

Final-phase runs: [rollback test](https://github.com/jaira26/nsh-data-pipeline/actions/runs/47680931085) (red on purpose), [nightly eval](https://github.com/jaira26/nsh-data-pipeline/actions/runs/47682870460), [API switched to the LLM](https://github.com/jaira26/nsh-data-pipeline/actions/runs/47701639316), [drift alert](https://github.com/jaira26/nsh-data-pipeline/actions/runs/47701989415), [monitor and retrain, drifted month](https://github.com/jaira26/nsh-data-pipeline/actions/runs/47687131683), [baseline month](https://github.com/jaira26/nsh-data-pipeline/actions/runs/47688577142).

Tests: `pytest tests/deploy tests/registry tests/retraining`. Decisions: rows 156–174 and 187–193 in [docs/decisions.md](docs/decisions.md).

---

All data in this project is synthetic; no real member data is used.
