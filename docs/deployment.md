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
| 12 | Observability (`deploy/observability.sh`): 4 log-based metrics, email channel(s), 7 alert policies, the dashboard | recipients come from the `alert-email-to` secret; no address in the repo |
| 13 | LLM service: identity `arp-llm-run`, placeholder service `arp-llm` (until the first LLM deploy) with custom audience `arp-llm`, CI may act as `arp-llm-run` | `--no-allow-unauthenticated`; `run.invoker` only for `arp-api-run`, `arp-reports-run` and CI; `arp-llm-run` has no roles |
| 14 | Reporting app (`deploy/ui_setup.sh`, also runs on its own): identity `arp-ui-run`, placeholder service `arp-ui` with custom audience `arp-ui`, demo-day identity `arp-warmup` | `--no-allow-unauthenticated`; `arp-ui-run` may only call `arp-api`; `arp-warmup` may only call `arp-api` and `arp-ui`; `arp-ui` may be opened by CI, `arp-warmup` and `INVOKERS` only |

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
| 4 LLM retrain | guards first (`llm_retraining`: cooldown 7 days, 1 job a week, new golden questions; history `state/retraining/llm_history.jsonl`) → `blocked` + email; then a GPU: submitted to Vertex AI (`finetune.vertex --command retrain`) when the project has GPU quota, otherwise `deferred` + email pointing to the upload route (decision 187) |
| 5 record | run summary, decisions + retrain report as an artifact, emails from `retraining.run` and step 4 |

A pull request that changes the workflow runs it read-only: the registry is only read, retraining runs with
`--dry-run`, nothing is deployed and the history is not saved.

## The LLM service `arp-llm`: `deploy/llm_deploy.sh`, `.github/workflows/llm-deploy.yml`

The text-to-SQL model runs in Ollama on Cloud Run, CPU only (decision 187): `Dockerfile.llm` bakes the model into
the image (the registry's production model, or the base `qwen2.5-coder:1.5b` before one is registered), so one
image is one model version, like the API. Settings: `params.yaml → deploy.llm` (4 vCPU, 8 GiB, min 0 / max 2,
concurrency 2, timeout 300 s).

| Step | What |
|---|---|
| 1 model | `MODEL=auto` (default): registry production, else the base model; `production`, `base` or a registry version |
| 2 skip | the same image is already live → `skipped` (`FORCE=1` redeploys) |
| 3 build | `docker buildx --platform linux/amd64 --push` to `nsh-docker/arp-llm` |
| 4 candidate | new revision with **no traffic**, tag `candidate`, private, custom audience `arp-llm` |
| 5 smoke | `/api/tags` lists `nsh-sql`, and `/api/chat` answers a JSON prompt within 180 s (cold start included) |
| 6 traffic | 100 % → smoke again → **automatic rollback** to the previous revision if it fails |
| 7 API | an `arp-api` revision on the live image with `API_ENGINE=nl2sql`, `LLM_BASE_URL` = `arp-llm`, `LLM_AUTH=google`, **no traffic**, tag `llm`; smoke `/health`, `/predict`, `/ask` (240 s), and `/health` + `/ask` must name engine `nl2sql` (`--expect-engine`); with `SWITCH_API=1` it gets 100 % (rolled back if the live check fails). The live image must be from this PR or later: an older one ignores `API_ENGINE` |
| 8 record | `reports/deploy/llm_deployment.json` + Cloud Logging `arp-deployments` (service `arp-llm`; ERROR on failed / rolled back) |

```bash
GCP_PROJECT_ID=nsh-capstone-hiral MODEL=base bash deploy/llm_deploy.sh           # by hand
GCP_PROJECT_ID=nsh-capstone-hiral MODEL=production SWITCH_API=1 bash deploy/llm_deploy.sh
```

**Live now: Kalpan's fine-tuned `v20261207-004247-ceccbc2`** (Q8_0), deployed below the gate and then promoted to
production by hand (decision 192), so `MODEL=auto` and `production` redeploy it. The base model comes back only with
`MODEL=base`.

The workflow runs on `main` when `Dockerfile.llm`, the script or the workflow change, by hand (Actions → LLM deploy:
model, switch_api, force), from `finetune.yml` after a promotion, and on a pull request labelled `llm-deploy-test`
(the API is tested but never switched). It emails **New LLM deployed**, **LLM deployment failed** or **LLM
deployment rolled back**. The API calls `arp-llm` with a Google ID token for audience `arp-llm` from its own
identity (`nl2sql/llm.py`, cached 45 minutes); nothing is public and there is no key.

## LLM registry and fine-tuning: `registry.llm`, `.github/workflows/finetune.yml`

Package `nsh-sql-model` in the `nsh-models` repository (decision 188); CI is the only writer. A bundle holds
`model/model.gguf`, `model/Modelfile`, `reports/eval.json`, `reports/fairness.json`, `model_card.md` and a manifest
with the GGUF's sha256 (checked on every fetch).

```bash
REGISTRY_BACKEND=gcp GCP_PROJECT_ID=nsh-capstone-hiral python -m nsh_pipeline.registry.llm production                       # what is in production
REGISTRY_BACKEND=gcp GCP_PROJECT_ID=nsh-capstone-hiral python -m nsh_pipeline.registry.llm promote --version <version>      # manual promotion or rollback
REGISTRY_BACKEND=gcp GCP_PROJECT_ID=nsh-capstone-hiral python -m nsh_pipeline.registry.llm fetch --version production --dest build/llm
```

Actions → **LLM fine-tune and register** (`source=upload`, the folder under `gs://nsh-capstone-hiral-vertex/uploads/`):
copy the export → warehouse + golden questions → serve it with Ollama on the runner → eval gate on validation
(against production's `eval.json`) and adversarial, fairness gate → `registry.llm register --promote` → email →
LLM deploy with `switch_api` when promoted. `source=vertex` submits the Vertex AI job when the project has GPU
quota, otherwise it records `deferred` and emails.

## The API with a real LLM on one machine: `docker-compose.llm.yaml`

Ollama serving the fine-tuned SQL model next to the serving image with `api.engine: nl2sql`, the same pair as
`arp-llm` + `arp-api` on Cloud Run. `LLM_MODEL_DIR` is a folder from `finetune.export` (`model.gguf` +
`Modelfile`); without it the base `qwen2.5-coder:1.5b` is pulled so the stack can be tried before fine-tuning.

```bash
python -m nsh_pipeline.deploy.stage --out build/serve                          # model + warehouse for the image
LLM_MODEL_DIR=models/llm/<run> docker compose -f docker-compose.llm.yaml up --build   # API :8080, Ollama :11434
```

## The reporting app `arp-ui`: `deploy/ui_deploy.sh`

Het's Streamlit app (`src/nsh_pipeline/ui`, [app.md](app.md)) runs as the private Cloud Run service `arp-ui`
(decision 191). It uses the **same image as the live `arp-api` revision**, started with `streamlit run`, so the app
never runs other code than the API. It calls the private API with a Google ID token from its own identity
`arp-ui-run` (`ARP_API_URL`, `ARP_API_AUTH=google`, `ARP_API_AUDIENCE=arp-api`); that identity may call `arp-api`
and nothing else. Settings: `params.yaml -> deploy.ui` (1 vCPU, 2 GiB, min 0 / max 2, session affinity, 1-hour
request timeout for the websocket).

The Deploy workflow runs it after `deploy/deploy.sh` (until `deploy/ui_setup.sh` has created the service it only
warns). Locally: `GCP_PROJECT_ID=nsh-capstone-hiral bash deploy/ui_deploy.sh [image]`.

| Step | What happens |
|---|---|
| 1 inputs | image (argument, else the live API revision's), the API URL, what `arp-ui` serves now |
| 2 skip | already serving this image for this API URL → `skipped` (`FORCE=1` deploys anyway) |
| 3 candidate | new revision with **no traffic**, tag `candidate`, private |
| 4 smoke | `/_stcore/health` is `ok`, the page is served, then **the app asks demo question 1**: the app's own code (Streamlit's AppTest) runs against the live API, types `deploy.demo.questions[0]` into the ask box and presses Generate; the answer must be `ok` with rows (`nsh_pipeline.deploy.ui_smoke`). Fail → traffic never moved, `failed`, email |
| 5 promote | 100 % to the new revision, the same smoke test on the live URL; fail → back to the previous revision, `rolled_back`, email |
| 6 record | `reports/deploy/ui_deployment.json` (run artifact) + Cloud Logging `arp-deployments` (`service: arp-ui`), so the "deployment failed or rolled back" alert covers the app too |

**Open the app** (anyone with `run.invoker` on `arp-ui`; no password, your own Google login):

```bash
gcloud run services proxy arp-ui --region us-east1 --project nsh-capstone-hiral
```

then <http://localhost:8080>. **Plan B** if Cloud Run is down: `streamlit run src/nsh_pipeline/ui/app.py` on a
laptop starts the app with its own local API (golden engine, no cloud at all); with `ARP_API_URL=<arp-api URL>
ARP_API_AUTH=google` it uses the cloud API with your gcloud login instead.

## Demo day: `deploy/demo_day.sh`

```bash
GCP_PROJECT_ID=nsh-capstone-hiral bash deploy/demo_day.sh on        # the day before / the morning of the demo
bash deploy/demo_day.sh status
bash deploy/demo_day.sh rollback arp-api                            # only if the live version misbehaves
bash deploy/demo_day.sh off                                         # after the demo
```

| `on` does | Why |
|---|---|
| min instances 1 on `arp-api`, `arp-llm`, `arp-ui` (service-level `--min`: no new revision, traffic unchanged) | no cold start in front of the audience |
| Cloud Scheduler jobs as `arp-warmup`: `arp-warmup-ui` (the app's health) every 5 minutes, and `arp-warmup-q1..q7` (`POST /ask` with each demo question) every 10 minutes, **each question in its own minute** (q1 at :00, q2 at :01, …; decision 193) | the API caches `ok` answers for an hour; the pings keep the 7 demo answers cached (milliseconds instead of 13–75 s on the CPU model) |
| pre-fill: asks the 7 demo questions now and prints status and time for each | the cache is warm before the first visitor; a question that is not `ok` is swapped in `params.yaml -> deploy.demo.questions` |
| tags each service's previous good revision `previous` (from the deployment records in `arp-deployments`) | rollback is one command; for `arp-api` the previous revision is the golden-engine one (fast, exact answers) |

`off` removes the service-level min instances (back to the revisions' own 0) and deletes the warm-up jobs; one CPU
instance of `arp-llm` left on costs a few dollars a day. The 7 demo questions are `params.yaml ->
deploy.demo.questions`; question 1 is also the app's deploy smoke test.

## Observability

Created by `deploy/setup.sh` step 12 (`deploy/observability.sh`, definitions in `deploy/monitoring/`). What to do
when an alert fires: [runbooks.md](runbooks.md).

| Signal | Source |
|---|---|
| Requests, status classes, latency p50 / p95 / p99, instances, CPU, memory, billable time | Cloud Run's built-in metrics |
| Requests by endpoint + status + role, latency by endpoint, feedback up / down | log-based metrics `arp_api_events` and `arp_api_latency_ms` from the API's audit lines (one JSON line per request) |
| Deployments by status and service | log-based metric `arp_deployments` from the deploy records (log `arp-deployments`, `arp-api` and `arp-llm`) |
| Quality: accuracy drop, leaks, drift | log-based metric `arp_quality` from `deploy/quality.py` (log `arp-quality`): one event per check from the nightly eval (llm-ci.yml, main and nightly) and from monitor-and-retrain's monitoring step; passed checks too, so the dashboard shows the history |
| Scheduled reports job runs by result | Cloud Run job metrics |
| Traces | Cloud Run's request logs carry the trace id; every audit line has the API's `request_id` |

| Alert | Fires when | Runbook |
|---|---|---|
| `arp-api: server errors` | more than 5 responses with 5xx in 5 minutes | [API errors](runbooks.md#api-errors) |
| `arp-api: slow responses` | p95 latency above 20 s for 10 minutes (the latency target) | [API slow](runbooks.md#api-slow) |
| `arp-api: deployment failed or rolled back` | the deploy record says `failed` or `rolled_back` | [Deploy failed](runbooks.md#deploy-failed) |
| `arp-reports: scheduled reports job failed` | a job execution failed | [Reports job failed](runbooks.md#reports-job-failed) |
| `NSH: accuracy drop` | the nightly eval gate or monitoring found an accuracy drop past its limit (LLM or denial model) | [Accuracy drop](runbooks.md#accuracy-drop) |
| `NSH: leak in answers (PHI or other tenant)` | the eval found `phi_leaks` or `tenant_leaks` above 0 | [Leak](runbooks.md#leak) |
| `NSH: drift detected` | monitoring found data, schema or question drift (LLM) or severe drift (denial model) | [Drift](runbooks.md#drift) |

Alerts go by email to the addresses in the Secret Manager secret `alert-email-to` (the same recipients as the
pipeline alerts); the budget alert goes to the billing admins. LLM deployments write to the same `arp-deployments`
log (service `arp-llm`), so the deployment alert covers them; `arp-llm`'s requests, latency and instances are
Cloud Run's built-in metrics.

## GPU quota

| When | Asked for | Result |
|---|---|---|
| 2026-12-06 | 1 NVIDIA L4 for Vertex AI custom training, `us-central1` | denied |
| 2026-12-06 | 1 NVIDIA L4 for Cloud Run (no zonal redundancy), `us-central1` | denied |
| (default) | Vertex AI training, **Spot (preemptible) NVIDIA T4** | **1** per region (`us-central1`, `us-east1`, `us-west1`): available, nothing to request |

The project-wide limit `GPUS_ALL_REGIONS` is 0, which Google sets for new billing accounts without payment
history; it also blocks a Compute Engine GPU VM. Check it with:

```bash
gcloud compute project-info describe --project nsh-capstone-hiral \
  --format='table(quotas.metric,quotas.limit)' --flatten=quotas | grep GPUS_ALL_REGIONS
```

**Vertex AI training has its own GPU quotas, separate from Compute Engine's** (decision 190): `GPUS_ALL_REGIONS` = 0
does not apply to it, and the default Spot T4 quota is 1. Verified on 2026-12-06 with a test job in this project
(`nsh-gpu-check-spot-t4`: n1-standard-8 + 1 Spot T4 as `nsh-finetune`, about 11 minutes including the first-time
set-up; it printed `CUDA available: True | GPU: Tesla T4`). So fine-tuning runs here as a Vertex AI Spot T4 job;
serving stays on CPU (`arp-llm`, decision 187), where a GPU would still need the denied Cloud Run L4 quota.

```bash
gcloud beta quotas info list --service=aiplatform.googleapis.com --project=nsh-capstone-hiral --format=json \
  | grep -A3 CustomModelTrainingPreemptibleT4      # Vertex AI Spot T4 training quota per region
```

Who may submit a job: CI and the people added as `FINETUNERS` (`deploy/setup.sh` step 9: Vertex AI User, may act as
`nsh-finetune`, objects in the Vertex bucket; logs viewer to follow the job). The job identity `nsh-finetune` may use
only its bucket and write logs.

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
| **API switched to the LLM** | [run 47701639316](https://github.com/jaira26/nsh-data-pipeline/actions/runs/47701639316) (LLM deploy, `switch_api`): `arp-llm` base 1.5B on CPU → candidate API `/ask` answered by engine `nl2sql` (model `nsh-sql`, 44 s on a cold CPU, 10 rows) → API 100 % on `arp-api-llm-base-7fde643-210944`, live smoke passed, `switched`; email "New LLM deployed … (API: switched)". A repeated question is answered from the cache in under 1 ms |
| **Drift alert** | [run 47701989415](https://github.com/jaira26/nsh-data-pipeline/actions/runs/47701989415) (monitor and retrain, 2025-06, `data_shift`): quality events `drift` failed for the LLM (2 of 5 columns) and the denial model (amount_usd PSI 0.31) → alert "NSH: drift detected"; accuracy within limits for both (no accuracy alert); denial retrain deferred (cooldown), LLM retrain guards allowed → deferred + emails |
| **Vertex AI Spot T4** | custom job `nsh-gpu-check-spot-t4` in `nsh-capstone-hiral` (2026-12-06): n1-standard-8 + 1 Spot T4 as `nsh-finetune`, succeeded in about 11 minutes, `CUDA available: True \| GPU: Tesla T4` (decision 190) |
| First LLM deploy from a branch | [run 47691049479](https://github.com/jaira26/nsh-data-pipeline/actions/runs/47691049479) (PR #64, label `llm-deploy-test`): base `qwen2.5-coder:1.5b` on `arp-llm` (CPU), candidate → smoke (4.6 s) → 100 % → smoke, `deployed`. Its API check passed on the *golden* engine because the live API image predates `API_ENGINE`; the smoke test now requires engine `nl2sql` |
| Automatic rollback by GitHub (final phase) | [run 47680931085](https://github.com/jaira26/nsh-data-pipeline/actions/runs/47680931085): `DEMO_FAIL=live`, the run is red on purpose; traffic returned to the previous revision, ALERT and RESOLVED emails for "deployment failed or rolled back" |
| Nightly eval (LLM CI) | [run 47682870460](https://github.com/jaira26/nsh-data-pipeline/actions/runs/47682870460): lint, tests, eval gate (validation + adversarial) green |
| Monitor and retrain, drifted month | [run 47687131683](https://github.com/jaira26/nsh-data-pipeline/actions/runs/47687131683): 2025-05 `data_shift`; denial model retrained, production kept (0.2664 vs 0.2667); LLM retrain deferred + email (no GPU) |
| Monitor and retrain, baseline month | [run 47688577142](https://github.com/jaira26/nsh-data-pipeline/actions/runs/47688577142): 2025-04, no drift for the LLM; denial retrain deferred by the cooldown + email |
| Monitor and retrain (read-only) | [run 47617570894](https://github.com/jaira26/nsh-data-pipeline/actions/runs/47617570894): period 2025-06, LLM retrain false, denial retrain true, retraining planned (dry run) |
| App setup (`deploy/ui_setup.sh`, decision 191) | identities `arp-ui-run` and `arp-warmup`, private placeholder `arp-ui` (custom audience `arp-ui`); `run.invoker` on `arp-api`: `arp-ui-run`, `arp-warmup`, CI; on `arp-ui`: `arp-warmup`, CI; no public binding |
| Demo questions on the CPU model | all 12 report templates answered `ok` through the live API on `nl2sql` (13–75 s each, cold); the app's own code (AppTest) asked demo question 1 through the live API with an ID token: `ok`, 10 rows |
| **App deployed** (`arp-ui`) | first try by Deploy [run 47711678490](https://github.com/jaira26/nsh-data-pipeline/actions/runs/47711678490): the API deployed, the app step stopped at the revision name (Cloud Run stores the image by digest; fixed: the commit comes from the API revision's `git-sha` label), recorded `failed`, traffic never moved. Then `deploy/ui_deploy.sh`: candidate → smoke (health, page, the app asks demo question 1: `ok`, 10 rows) → 100 % → smoke → `deployed`, revision `arp-ui-ceccbc2-225155` |
| App in a browser | through `gcloud run services proxy arp-ui`: role and 60 clients loaded from the API (the app's own ID token works), demo question 2 answered in 35.8 s, 4 rows, every guard check green |
| **App deployed by GitHub** | Deploy from the #69 merge: API then app, revision `arp-ui-0d3f60b-235951`, `deployed` |
| **Fine-tuned model live** (decision 192) | [run 47745799256](https://github.com/jaira26/nsh-data-pipeline/actions/runs/47745799256) (LLM deploy, `model=v20261207-004247-ceccbc2`, `switch_api`): image `arp-llm:v20261207-004247-ceccbc2-0d3f60b` (Ollama `nsh-sql`, Q8_0, 1.6 GB) → candidate smoke 5.5 s → 100 % → smoke → API candidate `/ask` on engine `nl2sql` in 48.7 s → API 100 % on `arp-api-llm-v20261207-004247-ceccbc2-0d3f6-040509`, `switched`. The live `arp-llm` lists `nsh-sql` with digest `62eddeb9e86c`, the one built in the run |
| **Demo-day rehearsal** (`demo_day.sh on`, then `off`) | min instances 1 on `arp-api`, `arp-llm`, `arp-ui`; 8 warm-up jobs; pre-fill on the fine-tuned model: 6 of 7 `ok` (36–47 s each when not cached). Question 5 "… by service category?" got `clarify` ("Which service category?"); reworded to "… for each service category?" in `deploy.demo.questions` and the report template (`ok`, 4 rows, 6 s). Rollback tagged `previous` on all three services; `off` removed min instances and all 8 jobs |
| **The warm-up flooded the model (fixed, decision 193)** | demo day 2026-12-07, demo mode on: at 22:35–22:36 UTC `arp-llm` answered `429 Too Many Requests` about 30 times, and a question asked in the app at that moment failed ("LLM error … 429"). The 7 cached answers had expired together and all 7 warm-ups re-asked the model in the same minute; `arp-llm` takes 4 at a time (2 instances × concurrency 2) and the API retries a 429 three times. The question warm-ups were paused during the demo (`gcloud scheduler jobs pause arp-warmup-q1..q7`); afterwards the same question as Client admin answered `ok` in 41 s. The fix staggers them: one per minute |
| **Fine-tuned model promoted by hand** (decision 192) | `registry.llm promote --version v20261207-004247-ceccbc2` (2026-12-07 04:25 UTC): production was `null`, now this version, with the team's reason recorded; `registry.llm production` returns it, so `MODEL=auto` deploys it |


## Next (final phase)

- **Identity-Aware Proxy** in front of the app once the app is chosen (decision 174): External OAuth consent screen
  and OAuth client in the console, IAP on the app service, then `api.trust_iap_header: true` and smoke tests that
  call through IAP.
- **A fine-tuned model that passes the gate** (85 % execution accuracy, 100 % on the adversarial set). Kalpan's
  first one (65.9 %) is live and in production by a team decision (decision 192); a candidate that passes the gate
  replaces it automatically (promotion, then LLM deploy with `switch_api`).
- **The React app** (`app/web/`, Jairaghavendra), if it replaces the Streamlit app: build it in the image and serve
  `app/web/dist` from the API (one service); `deploy/ui_deploy.sh` and the demo-day script stay as they are until then.
