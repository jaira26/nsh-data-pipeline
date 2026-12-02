# Retraining automation & notifications (phase 3)

Owner: Kalpan Pankajbhai Shah · Task assigner §2.6 / row 5 · Guidelines §5.3–5.5, §6.3

**Goal:** when monitoring finds data drift or model decay on new production data, retrain on the latest data
automatically, deploy the new model **only if it is better**, keep production otherwise, and tell the team
at every step.

## One command

```bash
python -m nsh_pipeline.retraining.run --period latest           # what the daily workflow runs
python -m nsh_pipeline.retraining.run --period 2025-09 --force  # skip cooldown / weekly limit / label guards
python -m nsh_pipeline.retraining.run --dry-run                  # decide and report only
```

Other flags: `--skip-monitoring` (use the existing `decision.json`), `--n-trials N` (Optuna trials per
model; CI uses 3), `--no-wait` (start the deploy workflow without waiting for it), `--params`.

## The loop

```
data/stream/<newest period>/                     (production data feed, Jairaghavendra §2.1)
   │  retraining.monitor_cmd → python -m nsh_pipeline.monitoring.run --period <p>   (Raj §2.4)
   ▼
reports/monitoring/<period>/decision.json        retrain: true/false + reasons
   │  trigger.py: skip / defer (guards) / retrain
   ▼
build_latest_window(<period>) → data/retraining/window/   train / validation / test, phase-2 format
   │  retraining.pipeline (same phase-2 commands as `dvc repro register`, on the window):
   │    train → evaluate (validation gate) → fairness (bias gate) → registry.promote (better than production?)
   ▼
reports/model/registry_decision.json
   ├── promoted → start .github/workflows/deploy.yml (Hiral §2.5) → wait → "deployed" mail
   └── kept (gate blocked or not better) → production stays → "kept" mail
reports/retraining/<period>/retrain.json · latest.json · history.jsonl · MLflow run stage=retraining
```

**Deploy only if better** is enforced by the phase-2 registry decision: the retrained model must pass the
validation gate and the bias gate, meet the validation minimums and beat production's PR-AUC, both scored on
the **new window's test split** (production is re-scored on it). Nothing in the loop can push a model around
those checks.

## Trigger and guards (`retraining/trigger.py`)

| Check (in order) | Result | Setting (`params.yaml → retraining`) |
|---|---|---|
| `decision.json → retrain` is false | **skip** (quiet, no mail) | `notify_on_skip: false` |
| fewer labelled swipes than the minimum (`performance.labels_available`, else `labels.parquet`) | **defer** `too_few_labels` | `min_labels: 500` |
| this period was already retrained for the same production model | **defer** `already_done` | — |
| last retrain started less than N days ago | **defer** `cooldown` | `cooldown_days: 3` |
| N retrains already started in the last 7 days | **defer** `weekly_limit` | `max_runs_per_week: 2` |
| otherwise | **retrain** | — |

`--force` skips the guards (never the `retrain: false` check). A retrain is written to the history **before**
training starts, so a crashing retrain still counts for the cooldown and the weekly limit (no crash loops).
In CI the history file is carried from run to run by the Actions cache.

## Notifications (`retraining/notify.py`)

Sent with the existing alerts (`utils/alerts.py`, email from Secret Manager in CI, Slack if configured).

| Event | When | Title |
|---|---|---|
| triggered | retrain starts (reasons + data window) | `NSH retraining triggered for <period>` |
| deferred | retrain needed, a guard held it back | `NSH retraining deferred for <period> (<guard>)` |
| promoted | the retrained model beat production | `NSH retraining promoted <version>` |
| deployed | the deploy run finished successfully | `NSH deployment: <version> is live` |
| kept | gate blocked or not better | `NSH retraining kept production <version>` |
| failed | monitoring, window, pipeline or redeploy failed | `NSH retraining failed for <period>` |

The registry stage runs with `--no-alerts` inside the loop, so there is one mail per outcome. The deploy
workflow can also send the "deployed" mail itself from its deployment record:

```bash
python -m nsh_pipeline.retraining.notify --event deployed --deployment reports/deploy/deployment.json
```

## Redeploy (`retraining/dispatch.py`)

A promotion made by the loop happens in `monitor-and-retrain.yml`, not in the model pipeline workflow that
`deploy.yml` listens to, so the loop starts `deploy.yml` itself (`workflow_dispatch` with the job's
`GITHUB_TOKEN`, permission `actions: write`; no extra secret), then follows the run for up to
`deploy_wait_minutes`. `deploy.yml` reads the production pointer, so no inputs are needed
(`deploy_inputs` exists if it ever defines some; `"{version}"` is replaced with the new version). With the
**local** test registry nothing is deployed: Cloud Run production did not change.

## Tracking

* `reports/retraining/<period>/retrain.json` (+ `latest.json`): trigger, guard, window (dates, rows and denial
  rate per split), every step with its exit code and duration, registry decision, deploy status,
  notifications, MLflow run id.
* MLflow run `retrain-<period>` (`stage=retraining`) with tags `trigger`, `trigger_reasons`, `data_window`,
  `retrain_period`, `retrain_id`, `outcome`, `production_before`, `new_version`.
* The training and bias runs of a retrain carry the same tags through `NSH_RUN_TAGS`
  (`modeling/tracking.run_tags`), so in the MLflow UI filter `tags.retrain_id = "<id>"` shows the whole retrain.

## Workflow (`.github/workflows/monitor-and-retrain.yml`)

Daily at 09:00 UTC and manual (Actions → **Monitor and retrain** → Run workflow; inputs `period`, `scenario`,
`force`, `dry_run`, `registry_backend`). Same image (`Dockerfile.train`), keyless GCP login and Secret
Manager alert settings as `train.yml`. Steps: base training data (`dvc repro build_training_set`, small
scale) → production feed (`python -m nsh_pipeline.stream.build`) → the loop → job summary → failure mail if
the loop never started → save history → upload reports and `mlflow.db`.

## Interfaces it relies on

| From | Used as | If missing |
|---|---|---|
| Jairaghavendra: `nsh_pipeline.stream.feed.build_latest_window(through_period)` | the window; may write the splits itself (`out_dir`) or return `{"train", "validation", "test"[, "card"]}` | `failed`: "nsh_pipeline.stream.feed is not installed" |
| Raj: `python -m nsh_pipeline.monitoring.run --period <p>` → `decision.json` | `retraining.monitor_cmd` | `failed`: "No monitoring decision" |
| Hiral: `.github/workflows/deploy.yml` (`workflow_dispatch`) | `retraining.deploy_workflow` | deploy status `dispatch_failed`, `failed` mail |

Every window is checked against the training-data contract (all splits, `TRAINING_COLUMNS`, both classes in
train) and **no swipe may be dated after the period it was built through**.

## Tests

`pytest tests/retraining` (offline, no GCP, no GitHub): every guard (retrain / skip / cooldown / weekly
limit / labels / already done / force), the window per period (newest period, contract, no future rows,
builder shapes), notification content per outcome, the GitHub dispatch and wait mocked, and the whole loop
with stand-in steps: baseline → nothing retrained; drift → retrain → promoted → redeployed with
notifications; not better → kept; blocked gate → kept; crash → failed; cooldown → deferred.

Before merging, the loop was also run once with the **real** phase-2 commands on the sample window
(monitoring decision and feed stubbed): train → validation gate → bias gate → registry promoted (local
registry), with the MLflow runs tagged by the retrain id and data window.
