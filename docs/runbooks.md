# Runbooks: serving on GCP

Owner: Hiral Hitesh Rana · final task assigner §5 (person 5) · Set-up: [deployment.md](deployment.md)

What to do when something goes wrong with the Cloud Run deployment. Every alert email links to one of these
sections. All commands use `--project nsh-capstone-hiral --region us-east1` (left out below for readability:
run `gcloud config set project nsh-capstone-hiral` and `gcloud config set run/region us-east1` once).

| Alert / situation | Section |
|---|---|
| `arp-api: server errors` | [API errors](#api-errors) |
| `arp-api: slow responses` | [API slow](#api-slow) |
| `arp-api: deployment failed or rolled back`, or the deploy email | [Deploy failed](#deploy-failed) |
| `arp-reports: scheduled reports job failed` | [Reports job failed](#reports-job-failed) |
| `NSH: accuracy drop` | [Accuracy drop](#accuracy-drop) |
| `NSH: leak in answers (PHI or other tenant)` | [Leak](#leak) |
| `NSH: drift detected` | [Drift](#drift) |
| `arp-llm` slow, broken, or its model must be rolled back | [LLM service](#llm-service-arp-llm) |
| Budget email (50 / 90 / 100 % of 50 USD) | [Cost](#cost) |
| A revision passed its smoke tests but answers wrongly | [Manual rollback](#manual-rollback) |
| GPU work refused / quota | [GPU quota](#gpu-quota) |
| Everything set up from scratch, or a step missing | [Re-run the set-up](#re-run-the-set-up) |

Where to look first: the dashboard **NSH ARP: serving (arp-api)** (Cloud Monitoring → Dashboards), then the logs.

```bash
gcloud run services describe arp-api --format 'value(status.traffic)'   # which revision gets the traffic
gcloud run revisions list --service arp-api --limit 5                   # newest revisions + their labels
gcloud logging read 'resource.type="cloud_run_revision" AND resource.labels.service_name="arp-api" AND severity>=ERROR' --limit 20 --freshness 1h
```

## API errors

More than 5 responses with status 5xx in 5 minutes.

1. Read the errors (command above). The audit line of each request has `event`, `status` and `request_id`.
2. **Started right after a deploy?** Roll back to the previous revision ([Manual rollback](#manual-rollback)), then
   fix the code on a branch. The deploy workflow redeploys when the fix is merged.
3. **Firestore errors** (`firestore.googleapis.com` in the traceback): check the database exists and the runtime
   identity still has `roles/datastore.user` (`bash deploy/setup.sh` re-grants it).
4. **Out of memory** (`Memory limit ... exceeded`): raise `deploy.memory` in `params.yaml` and redeploy.
5. The incident closes by itself 30 minutes after the errors stop.

## API slow

p95 latency above 20 s (the latency target: p50 ≤ 10 s, p95 ≤ 20 s) for 10 minutes. A single cold start (scale
to zero) does not trigger it. With the API on the LLM, check `arp-llm` first ([LLM service](#llm-service-arp-llm)).

1. Dashboard: is it all endpoints or one? ("Latency by endpoint" uses the API's own `latency_ms`.)
2. **All, with instances at the maximum (3):** more traffic than expected; raise `deploy.max_instances` or
   `deploy.concurrency` in `params.yaml` (cost goes up) and redeploy.
3. **`ask` only:** the SQL engine or the warehouse query is slow; check the audit lines for the slow questions
   (`jsonPayload.event="ask" AND jsonPayload.latency_ms>10000`). Cached answers return in milliseconds.
4. **CPU near 100 %:** raise `deploy.cpu` to 2.

## Deploy failed

`deploy/deploy.sh` recorded `failed` (the candidate never got traffic) or `rolled_back` (it got traffic, failed the
live smoke test, and traffic went back). In both cases **users are on the previous, working revision**.

1. Open the workflow run (Actions → Deploy) or `reports/deploy/deployment.json` in its artifact: `reason` says what
   failed (`/health` model version, `/predict` answer or latency).
2. `gcloud run revisions describe <new revision>`, then the logs of that revision, for the cause.
3. Fix on a branch; label the pull request `deploy-test` to try a full deploy before merging.
4. The demo of this path: Actions → Deploy → Run workflow → demo failure `live` (records `rolled_back` on purpose).

## Reports job failed

An execution of the Cloud Run job `arp-reports` (scheduled report emails) failed.

```bash
gcloud run jobs executions list --job arp-reports --limit 5
gcloud logging read 'resource.type="cloud_run_job" AND resource.labels.job_name="arp-reports"' --limit 30 --freshness 2h
gcloud run jobs execute arp-reports --wait        # run it again once fixed
```

- **SMTP login failed:** the password in Secret Manager (`smtp-password`) changed or expired. Add a new version
  (`gcloud secrets versions add smtp-password --data-file=-`); the next run uses `latest`.
- **Permission denied on Firestore or the secret:** `bash deploy/setup.sh` re-grants the job identity.
- **One report fails:** `run-due` keeps going with the others; the failing one has `last_status` set in Firestore.
- A missed hour is not lost: the next run sends every report whose time has passed since its last run.

## Manual rollback

```bash
gcloud run revisions list --service arp-api --limit 5    # labels model-version and git-sha say what each serves
gcloud run services update-traffic arp-api --to-revisions <previous revision>=100
```

The model rolls back with the revision (it is inside the image). To make the next deploy use an older model,
roll back the registry's production pointer ([model_registry.md](model_registry.md)) and run the Deploy workflow.
Then move the reports job to the same image: `bash deploy/reports_job.sh <image of that revision>`.

## Accuracy drop

The nightly eval's gate (LLM execution accuracy more than 5 points below main, or below 85 %) or monitoring
(the month's golden questions more than 5 points below the baseline; the denial model's PR-AUC more than 0.05
below its test split) failed. The alert's log entry (`logName:"/logs/arp-quality"`) names the model, the check,
the period and the run.

```bash
gcloud logging read 'logName:"/logs/arp-quality" AND jsonPayload.result="failed"' --limit 5 --freshness 2d
```

1. Open the run in the entry's `run_url`: the eval report (artifact `llm-eval-<run>`) or the decision
   (`monitor-and-retrain-<run>`) lists the questions or features behind the drop.
2. **A code or prompt change caused it** (the nightly eval right after a merge): revert the pull request. The prompt
   is versioned in code (`nl2sql/prompt.py → PROMPT_VERSION`, recorded in every answer and eval report), so rolling
   back a prompt is `git revert` of its commit as a pull request; LLM CI re-runs the gate before it merges.
3. **A model caused it** (right after an LLM or denial deploy): roll the model back, see
   [LLM service](#llm-service-arp-llm) or [Manual rollback](#manual-rollback).
4. **The data changed** (monitoring, no deploy): monitor-and-retrain already decided; the denial model retrains
   through its guards, the LLM retrain is deferred until a fine-tuned model is uploaded (decision 187).

## Leak

An answer in the eval contained a PHI identifier or another tenant's rows. **Severity critical:** the guard
(Raj, `guard/`) let something through.

1. Find the question in the eval report (`phi_leaks` / `tenant_leaks` rows in `reports/evals/<split>/eval.json`).
2. If the change that caused it is already live: move the API back to the previous revision now
   (`gcloud run services update-traffic arp-api --to-revisions <previous>=100`).
3. Fix the guard rule in a pull request with a test for the question; the eval gate (100 % no leaks) must pass
   before it merges.

## Drift

Monitoring found data, schema or question drift (LLM) or severe drift (denial model) for the month. The alert
only reports; monitor-and-retrain decides about retraining with its guards.

1. Read the decision: `reports/monitoring/<period>/decision.json` (LLM) or `reports/monitoring/denial/<period>/`
   (denial model, with the Evidently report) in the run's artifact.
2. **Schema drift:** a governed column is missing or changed: fix the semantic layer or the feed before anything
   else (answers can be wrong).
3. **Data or question drift:** check the retraining email of the same run (triggered, deferred or kept); force a
   retrain by hand only if the guards blocked it and the drift is real: Actions → Monitor and retrain → force.
4. The denial monitor also flags natural month-to-month drift (share of drifted features at the limit); if it
   repeats every month with no accuracy drop, ask Raj to review `monitoring.denial` thresholds.

## LLM service (`arp-llm`)

**Slow `/ask` or timeouts.** A cold start loads the model (up to ~1 minute on CPU). Check `arp-llm`'s instances and
latency in Cloud Run; the API waits up to 300 s. If the LLM is broken, move the API back to the deterministic engine:
the previous `arp-api` revision (`gcloud run revisions list --service arp-api`) to 100 %.

**Roll back the model.**

```bash
REGISTRY_BACKEND=gcp GCP_PROJECT_ID=nsh-capstone-hiral python -m nsh_pipeline.registry.llm production                                 # current version
gcloud run revisions list --service arp-llm --limit 5                          # label model-version on each
gcloud run services update-traffic arp-llm --to-revisions <previous revision>=100   # immediate
REGISTRY_BACKEND=gcp GCP_PROJECT_ID=nsh-capstone-hiral python -m nsh_pipeline.registry.llm promote --version <older version>          # so the next deploy keeps it
```

**LLM deployment failed or rolled back.** The email and `reports/deploy/llm_deployment.json` (run artifact) say
which step failed; traffic is already back on the previous revision. Re-run Actions → LLM deploy after the fix.

**Demo day** ([deployment.md](deployment.md#demo-day-deploydemo_daysh)). The day before:
`GCP_PROJECT_ID=nsh-capstone-hiral bash deploy/demo_day.sh on` (min instances 1 on `arp-api`, `arp-llm`, `arp-ui`;
the app pinged every 5 minutes and each demo question re-asked every 10 minutes in its own minute; the 7 demo
answers cached; previous revisions tagged). Read its pre-fill lines: every demo
question must say `ok`, otherwise swap it in `params.yaml -> deploy.demo.questions` and run `on` again. Open the app
once through `gcloud run services proxy arp-ui --region us-east1` and click two demo questions. During the demo, if
the live version misbehaves: `bash deploy/demo_day.sh rollback arp-api` (or `arp-llm`, `arp-ui`); if Cloud Run is
down, plan B is `streamlit run src/nsh_pipeline/ui/app.py` on a laptop (local API, golden engine). If the app says
"LLM error … 429: Too Many Requests", `arp-llm` is busy (it answers 4 questions at a time): wait a minute and
press Generate again; if it keeps happening, pause the question warm-ups
(`for i in 1 2 3 4 5 6 7; do gcloud scheduler jobs pause arp-warmup-q$i --location us-east1; done`, decision 193). After the demo:
`bash deploy/demo_day.sh off` (one CPU instance left on costs a few dollars a day).

**App deployment failed or rolled back** (`arp-ui`). `reports/deploy/ui_deployment.json` (run artifact) has the
smoke result: `app_health` / `app_page` failing means the container did not start (Cloud Run logs of `arp-ui`:
a missing `.streamlit` or a crash on import); `ask_in_app` failing with HTTP 401/403 means `arp-ui-run` lost
`run.invoker` on `arp-api` (run `bash deploy/ui_setup.sh`); with `status failed` the API itself could not answer
demo question 1 (see "LLM service" above). Traffic is already on the previous revision.

## Cost

Normal cost is close to zero: scale to zero, at most 3 instances, an hourly job of under a minute, Firestore and
Cloud Monitoring within their free tiers, the 10 newest images kept.

1. Billing → Reports, grouped by service, for the last 7 days.
2. **Cloud Run high:** `min_instances` must be 0 (`gcloud run services describe arp-api --format 'value(spec.template.metadata.annotations)'`).
3. **Artifact Registry high:** the cleanup policy keeps 10 images; `bash deploy/setup.sh` re-applies it.
4. **`arp-llm`, `arp-ui`:** min instances must be 0 except on demo day (`bash deploy/demo_day.sh status`; `off`
   removes them and the warm-up jobs); a GPU service (once approved) the same.
5. The budget only sends emails; it never stops a service.

## GPU quota

Both L4 quota requests were denied and the Compute Engine limit `GPUS_ALL_REGIONS` is 0 (decision 164), but
**Vertex AI training has its own quota: 1 Spot T4 per region** (decision 190;
[deployment.md](deployment.md#gpu-quota)). A fine-tuning job must ask for `NVIDIA_TESLA_T4` with Spot scheduling
(on-demand T4 and L4 are 0). A job that stays *Pending* for a long time is waiting for a free Spot T4: wait, or
try another region with Spot T4 quota (`us-east1`, `us-west1`). A Spot job can be stopped by Google; it restarts
and resumes from its last checkpoint. Compute Engine check:

```bash
gcloud compute project-info describe --format='table(quotas.metric,quotas.limit)' --flatten=quotas | grep GPUS_ALL_REGIONS
```

## Re-run the set-up

`deploy/setup.sh` creates only what is missing and prints `exists` for the rest; `DRY_RUN=1` shows the changes
first. Step 12 (observability) can run alone: `bash deploy/observability.sh`. A log-based metric created a moment
before can take a minute to be usable in an alert policy; the script retries once.

```bash
DRY_RUN=1 GCP_PROJECT_ID=nsh-capstone-hiral bash deploy/setup.sh
GCP_PROJECT_ID=nsh-capstone-hiral bash deploy/setup.sh
```
