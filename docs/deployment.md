# Cloud deployment & CD on GCP

Owner: Hiral Hitesh Rana · Deployment guidelines §2, §3.1–3.3, §6.1–6.2, §6.4 · final task assigner §5 (person 5)
Settings: `params.yaml → deploy` · Code: `deploy/setup.sh`, `deploy/deploy.sh`, `src/nsh_pipeline/deploy/`,
`Dockerfile.serve`, `.github/workflows/deploy.yml` · Decisions: rows 156–174 in [decisions.md](decisions.md)

The Ask API (`arp-api`: `/predict`, `/health`, `/metrics`, `/ask`, …) runs on Cloud Run with the registry's
production denial model inside the image. A promoted model or a serving-code change on `main` goes live with no
manual step: GitHub Actions logs in without a key, builds the image, starts a new revision with no traffic, smoke
tests it, moves the traffic, smoke tests again and rolls back by itself if anything fails. Every attempt is recorded.

## Decision

| Question | Decision | Why |
|---|---|---|
| Cloud or edge | **Cloud** | Users and NSH's reporting systems call one central service; no device constraint, so edge (guidelines §4) does not apply |
| Provider | **Google Cloud Platform**, project `nsh-capstone-hiral` | Already hosts the model registry (Artifact Registry), keyless GitHub login (WIF) and the alert secrets |
| Service | **Cloud Run**, service `arp-api` | One container per version, HTTPS, scale to zero, per-request billing, revision history with instant rollback, Cloud Logging and Monitoring built in. GKE adds cluster work we don't need; Vertex AI endpoints keep a node running |
| Model in the service | **Baked into the image** at build time | The production bundle is staged into the image as a one-version local registry (`REGISTRY_BACKEND=local`). One image = one model version, so rolling back a revision also rolls back the model; the container needs no GCP roles |
| Access | **Authenticated** (Cloud Run IAM, `roles/run.invoker`) | The API returns denial-risk scores; it is not public |

## Service settings

| Setting | Value | Reason |
|---|---|---|
| Region | us-east1 | Same as the registry |
| CPU / memory | 1 vCPU / 2 GiB | pandas, scikit-learn, LightGBM and DuckDB in one process |
| Instances | min 0, max 3 | Scale to zero when idle; cap the cost |
| Concurrency | 20 | Requests are small and quick |
| Timeout | 60 s | Batch `/predict` of up to 1000 swipes |
| Image | `us-east1-docker.pkg.dev/<project>/nsh-docker/arp-api:<model_version>-<sha7>` | Every tag names its model and its code |
| Revision labels | `model-version`, `git-sha` | Cloud Run stores images by digest; the labels say what each revision serves |
| Runtime identity | `arp-api-run` service account, Firestore user only | The model is inside the image; saved reports and feedback are in Firestore |

## Infrastructure as code: `deploy/setup.sh`

One idempotent script creates everything; a second run changes nothing (`exists`). `DRY_RUN=1` prints the
commands without running them.

```bash
DRY_RUN=1 GCP_PROJECT_ID=nsh-capstone-hiral bash deploy/setup.sh   # show what would change
GCP_PROJECT_ID=nsh-capstone-hiral bash deploy/setup.sh             # create / update
INVOKERS="user:a@example.com" GCP_PROJECT_ID=... bash deploy/setup.sh     # optional: more people who may call it
FINETUNERS="user:a@example.com" GCP_PROJECT_ID=... bash deploy/setup.sh   # optional: more people who may submit Vertex AI jobs
```

| Step | Creates | Least privilege |
|---|---|---|
| 1 | Enables Cloud Run, Artifact Registry, IAM, Logging, Monitoring, Budget, Vertex AI, Cloud Storage, Firestore, Cloud Scheduler, Secret Manager APIs | — |
| 2 | Docker repository `nsh-docker` + cleanup policy (keep the 10 newest images, delete older) | — |
| 3 | Runtime service account `arp-api-run` | only `datastore.user` (step 10) |
| 4 | Roles for the CI identity `nsh-model-ci` | writer on `nsh-docker` only; `run.developer`; may act as `arp-api-run` only; log writer |
| 5 | Service `arp-api` (placeholder image until the first deploy) | `--no-allow-unauthenticated` |
| 6 | Custom audience `arp-api` | one CI identity token works for the candidate URL and the live URL |
| 7 | `roles/run.invoker` for CI (+ `INVOKERS`) | nobody else can call the service |
| 8 | Budget `nsh-capstone-hiral monthly`: 50 USD, email at 50 / 90 / 100 % and forecast 100 % | emails go to the billing admins; no address in the repo |
| 9 | Vertex AI fine-tuning: bucket `gs://nsh-capstone-hiral-vertex` (us-central1) and job identity `nsh-finetune`; CI (+ `FINETUNERS`) may submit jobs | the job may use its bucket and write logs, nothing else; submitters may act as `nsh-finetune` only |
| 10 | Firestore database `(default)` (Native, us-east1); job identity `arp-reports-run` | `datastore.user` for `arp-api-run` and `arp-reports-run` only |
| 11 | Cloud Run job `arp-reports` + Cloud Scheduler job `arp-reports` (every hour at :05 UTC) with identity `arp-scheduler` | the job may read only the `smtp-password` secret; the scheduler may only start this job |
| 12 | Observability (`deploy/observability.sh`): 3 log-based metrics, email channel(s), 4 alert policies, the dashboard | recipients come from the `alert-email-to` secret; no address in the repo |

The GCP project, Workload Identity Federation and the alert secrets come from phase 2
([model_registry.md](model_registry.md), "GCP setup").

## How a deployment happens: `deploy/deploy.sh`

The same script runs on a laptop (your gcloud login) and in GitHub Actions (keyless).

| Step | What | On failure |
|---|---|---|
| 1 stage | `nsh_pipeline.deploy.stage`: read the registry's production pointer, fetch that model bundle and the warehouse into `build/serve/`, write `stage.json`. The warehouse's `swipe_risk` must have been scored by that same model | stop (re-score first) |
| 2 skip | Read the serving revision's labels; if it already serves this model + commit, record `skipped` and stop (`FORCE=1` deploys anyway) | — |
| 3 build | `Dockerfile.serve` for linux/amd64, push to `nsh-docker` | stop, nothing changed |
| 4 candidate | New revision with **no traffic**, reachable only at its `candidate` tag URL | record `failed`, alert |
| 5 smoke | `nsh_pipeline.deploy.smoke` on the candidate: `/health` reports the expected model version, `/predict` answers a sample swipe within 3 s (5 retries), `/ask` answers a golden question (`deploy.smoke_test.ask_question`) with rows | record `failed`, alert; traffic never moved |
| 6 promote | 100 % of traffic to the new revision, smoke test the live URL | traffic back to the previous revision, record `rolled_back`, alert |
| 7 record | `reports/deploy/deployment.json` (latest) + `history.jsonl` (all), one JSON line to Cloud Logging (log `arp-deployments`, severity ERROR for failed / rolled back), the GitHub run summary | — |

Run it by hand:

```bash
GCP_PROJECT_ID=nsh-capstone-hiral bash deploy/deploy.sh                    # deploy production (skips if live)
FORCE=1 GCP_PROJECT_ID=nsh-capstone-hiral bash deploy/deploy.sh            # redeploy the same image
FORCE=1 DEMO_FAIL=live GCP_PROJECT_ID=nsh-capstone-hiral bash deploy/deploy.sh   # show the automatic rollback
```

`DEMO_FAIL=candidate|live` makes that smoke test expect a wrong model version on purpose, to show the safe
failure (`failed`, traffic never moved) or the automatic rollback (`rolled_back`).

## Continuous deployment: `.github/workflows/deploy.yml`

| Event | What happens |
|---|---|
| Model pipeline on `main` finished and its registry decision says **promoted** | deploy (a kept production model deploys nothing) |
| Push to `main` that changes serving code (`src/`, `evals/`, `params.yaml`, `pyproject.toml`, `requirements.txt`, `Dockerfile.serve`, `deploy/`) | deploy |
| Actions tab → Deploy → Run workflow | deploy; options: force, demo failure |
| Pull request | checks only; the label `deploy-test` runs a full deploy from the branch |

Jobs: `check` (actionlint, shellcheck, `pytest tests/deploy`) → `gate` (should this event deploy?) → `deploy`
(keyless login + identity token with audience `arp-api`, alert secrets from Secret Manager, warehouse built from the
released dataset, `deploy/deploy.sh`, record uploaded as an artifact). One deploy at a time; a running deploy is
never cancelled. No GitHub secrets: the workflow holds identifiers only.

## Re-scoring `swipe_risk` before a denial-model redeploy

`/predict` scores with the model inside the image, and `/ask` answers risk questions from the warehouse's
`swipe_risk` table. Both must come from the same model, so a new denial model is deployed only together with fresh
scores:

1. The deploy workflow re-scores every swipe with the registry's production model
   (`python -m nsh_pipeline.scoring.run`, `REGISTRY_BACKEND=gcp`), then builds the warehouse.
2. `nsh_pipeline.deploy.stage` reads which model scored the warehouse (`meta.build_info → scoring.model_version`) and
   stops the deploy if it is not the production model (`deploy.require_current_scores: true`). `stage.json` and the
   deployment record carry `swipe_risk_model_version`.

Locally: `dvc repro build_warehouse` (scoring runs first), then `bash deploy/deploy.sh`.

## Rollback

- **Automatic**: a failed live smoke test moves traffic back to the previous revision (step 6) and emails the team.
- **Manual** (a revision that passed its smoke tests but misbehaves later):

```bash
gcloud run revisions list --service arp-api --region us-east1
gcloud run services update-traffic arp-api --region us-east1 --to-revisions <previous-revision>=100
```

The model rolls back with the revision, because it is inside the image. To change which model the *next* deploy
uses, roll back the registry's production pointer ([model_registry.md](model_registry.md)) and run the workflow.

## Cost controls

Scale to zero (min 0 instances) and at most 3 instances; the 10 newest images are kept and older ones deleted;
a 50 USD monthly budget alert on the project. The budget only alerts; it never stops a service.

## Call the service

```bash
URL=$(gcloud run services describe arp-api --region us-east1 --format 'value(status.url)')
curl -H "Authorization: Bearer $(gcloud auth print-identity-token)" "$URL/health"
gcloud run services proxy arp-api --region us-east1 --port 8090   # then http://localhost:8090/docs
```

Your Google account needs `roles/run.invoker` on the service (`INVOKERS=...` in `setup.sh`).

## Saved reports, feedback and scheduled emails

| Piece | On Cloud Run | Locally |
|---|---|---|
| Saved reports | Firestore collection `reports` (one document per report, id = report id) | `api.reports_file` |
| Feedback | Firestore collection `feedback` (one document per thumbs up / down) | `api.feedback_file` |
| Scheduled emails | Cloud Scheduler `arp-reports` → Cloud Run job `arp-reports` runs `python -m nsh_pipeline.api.reports run-due` every hour at :05 UTC | run the same command by hand |

`deploy/deploy.sh` sets `API_STORE_BACKEND=firestore` on every new revision and, once the live smoke test passes,
moves the job to the same image (`deploy/reports_job.sh`). The job gets the SMTP settings from the deploy workflow and
the password from Secret Manager; without them it logs the emails instead of sending them.

```bash
gcloud run jobs execute arp-reports --region us-east1 --wait          # run the due reports now
gcloud run jobs executions list --job arp-reports --region us-east1  # past runs
gcloud scheduler jobs describe arp-reports --location us-east1       # schedule and last attempt
```

## LLM CI and the nightly eval: `.github/workflows/llm-ci.yml`

On every pull request that touches the text-to-SQL stack (`nl2sql`, `guard`, `evals`, `semantic`, `finetune`, `api`,
`semantic_layer/`, `evals/`), on `main`, and every night at 05:00 UTC: ruff and the stack's tests, then the warehouse
and golden questions are built from the released dataset and the offline eval gate runs on the validation split and
the adversarial prompts (`params.yaml → evals.gate`: accuracy, refusals, no PHI or tenant leak). A failed gate fails
the run; `eval.json` of each split is uploaded and summarised. No GPU, no secrets. With Kalpan's engine on a GPU the
same steps take `--model nl2sql`.

## Monitor and retrain: `.github/workflows/monitor-and-retrain.yml`

Daily at 06:30 UTC and by hand (Actions → Monitor and retrain → Run workflow: period, drift scenario, force).

| Step | What |
|---|---|
| 1 data | released dataset → processed → training set, monthly feed, warehouse with production scores, golden questions |
| 2 monitor | LLM: `monitoring.run`; denial model: `monitoring.denial` against the registry's production model; the decision files decide, not the exit codes (exit 2 = could not run → the workflow fails at the end) |
| 3 denial retrain | `retraining.run` with its guards (decision, cooldown 7 days, at most 2 a week, 500 labelled rows); the history lives in `gs://nsh-capstone-hiral-vertex/state/retraining/` so the guards work across runs. Outcome `deployed` (promoted) starts the Deploy workflow, which re-scores `swipe_risk`, smoke tests and rolls back by itself |
| 4 LLM retrain | needs a GPU: submitted to Vertex AI (`finetune.vertex --command retrain`) when the project has GPU quota, otherwise recorded as `deferred` and emailed (decision 164) |
| 5 record | run summary, decisions + retrain report as an artifact, emails from `retraining.run` and step 4 |

A pull request that changes the workflow runs it read-only: the registry is only read, retraining runs with
`--dry-run`, nothing is deployed and the history is not saved.

## The API with a real LLM on one machine: `docker-compose.llm.yaml`

Ollama serving the fine-tuned SQL model next to the serving image with `api.engine: nl2sql`, the same pair that
runs on Cloud Run once a GPU is approved. `LLM_MODEL_DIR` is a folder from `finetune.export` (`model.gguf` +
`Modelfile`); without it the base `qwen2.5-coder:1.5b` is pulled so the stack can be tried before fine-tuning.

```bash
python -m nsh_pipeline.deploy.stage --out build/serve                          # model + warehouse for the image
LLM_MODEL_DIR=models/llm/<run> docker compose -f docker-compose.llm.yaml up --build   # API :8080, Ollama :11434
```

## Observability

Created by `deploy/setup.sh` step 12 (`deploy/observability.sh`, definitions in `deploy/monitoring/`). What to do
when an alert fires: [runbooks.md](runbooks.md).

| Signal | Source |
|---|---|
| Requests, status classes, latency p50 / p95 / p99, instances, CPU, memory, billable time | Cloud Run's built-in metrics |
| Requests by endpoint + status + role, latency by endpoint, feedback up / down | log-based metrics `arp_api_events` and `arp_api_latency_ms` from the API's audit lines (one JSON line per request) |
| Deployments by status | log-based metric `arp_deployments` from the deploy records (log `arp-deployments`) |
| Scheduled reports job runs by result | Cloud Run job metrics |
| Traces | Cloud Run's request logs carry the trace id; every audit line has the API's `request_id` |

| Alert | Fires when | Runbook |
|---|---|---|
| `arp-api: server errors` | more than 5 responses with 5xx in 5 minutes | [API errors](runbooks.md#api-errors) |
| `arp-api: slow responses` | p95 latency above 10 s for 10 minutes | [API slow](runbooks.md#api-slow) |
| `arp-api: deployment failed or rolled back` | the deploy record says `failed` or `rolled_back` | [Deploy failed](runbooks.md#deploy-failed) |
| `arp-reports: scheduled reports job failed` | a job execution failed | [Reports job failed](runbooks.md#reports-job-failed) |

Alerts go by email to the addresses in the Secret Manager secret `alert-email-to` (the same recipients as the
pipeline alerts); the budget alert goes to the billing admins. LLM token counts and GPU utilisation join the
dashboard with the `arp-llm` service, once a GPU is approved (decision 164).

## GPU quota

| When | Asked for | Result |
|---|---|---|
| 2026-12-06 | 1 NVIDIA L4 for Vertex AI custom training, `us-central1` | denied |
| 2026-12-06 | 1 NVIDIA L4 for Cloud Run (no zonal redundancy), `us-central1` | denied |

The project-wide limit `GPUS_ALL_REGIONS` is 0, which Google sets for new billing accounts without payment
history; it also blocks a Compute Engine GPU VM. Check it with:

```bash
gcloud compute project-info describe --project nsh-capstone-hiral \
  --format='table(quotas.metric,quotas.limit)' --flatten=quotas | grep GPUS_ALL_REGIONS
```

Until a GPU is approved nothing that needs one is deployed (decision 164). The fallback for the SQL model is the
1.5B model (`finetune.quick_model`) as GGUF on a CPU Cloud Run instance. Next request: `GPUS_ALL_REGIONS` = 1
first, then the two L4 quotas (console → IAM & Admin → Quotas & System Limits, or `gcloud beta quotas preferences
create ... --billing-project=nsh-capstone-hiral`).

## Evidence

| What | Where |
|---|---|
| Full deploy from a branch, run by GitHub | [run 47600617788](https://github.com/jaira26/nsh-data-pipeline/actions/runs/47600617788): candidate → smoke → 100 % → smoke → `deployed`, `/predict` in 132 ms |
| Automatic rollback | `FORCE=1 DEMO_FAIL=live` run: the new revision got traffic, failed the live smoke test, traffic returned to the previous revision, recorded `rolled_back` (ERROR) |
| Skip when already live | `status: skipped`, "already serving …" |
| Records | `reports/deploy/deployment.json` (run artifact `deployment-<run id>`), Cloud Logging log `arp-deployments` |
| Firestore backend + reports job moved to the new image | [run 47616327919](https://github.com/jaira26/nsh-data-pipeline/actions/runs/47616327919) (PR #58, label `deploy-test`): `API_STORE_BACKEND=firestore` on the revision, job `arp-reports` on the same image |
| `/ask` smoke test + re-scored `swipe_risk` | [run 47617205937](https://github.com/jaira26/nsh-data-pipeline/actions/runs/47617205937) (PR #60): stage confirmed the warehouse was scored by `v20261204-182504-fa01231`; `/health`, `/predict` and `/ask` passed on the candidate and the live URL |
| Saved report, schedule and feedback in Firestore | through the live API: `/ask` (10 rows) → `POST /reports` → `/reports/{id}/schedule` (weekly) → `POST /feedback`; both documents read back from Firestore |
| Scheduled reports job | `gcloud run jobs execute arp-reports --wait`: execution `arp-reports-gkntw` succeeded (read Firestore, nothing due) |
| Monitor and retrain (read-only) | [run 47617570894](https://github.com/jaira26/nsh-data-pipeline/actions/runs/47617570894): period 2025-06, LLM retrain false, denial retrain true, retraining planned (dry run) |


## Next (final phase)

- **Identity-Aware Proxy** in front of the app once the app is chosen (decision 174): External OAuth consent screen
  and OAuth client in the console, IAP on the app service, then `api.trust_iap_header: true` and smoke tests that
  call through IAP.
- **The GPU model service `arp-llm`** once a GPU is approved (decision 164); until then `docker-compose.llm.yaml`
  runs the same pair on one machine.
- **The web app build in the image**, once Het and Jairaj choose Streamlit or React.
