# Denial-model retraining loop (`nsh_pipeline.retraining`)

Final phase, Kalpan. When monitoring says the denial model has drifted or decayed, retrain it on the latest
data through the unchanged phase-2 gates, deploy it only if it is better, re-score `swipe_risk`, and tell people.

```bash
python -m nsh_pipeline.retraining.run --period 2025-06            # what the scheduled workflow runs
python -m nsh_pipeline.retraining.run --period 2025-06 --force    # manual: ignore the decision and guards
python -m nsh_pipeline.retraining.run --period 2025-06 --dry-run  # show the plan
```

| Step | Detail |
|---|---|
| Decision | `reports/monitoring/denial/<period>/decision.json` from monitoring (Raj): `retrain` + `reasons`. Missing or `retrain: false` → **skipped** |
| Guards | Cooldown (`cooldown_days`, 7), at most `max_per_week` (2) retrains in 7 days, at least `min_labelled_rows` (500) in the latest window → **deferred** |
| Pipeline | `stream.window --through <period>` → `modeling.train` → `modeling.evaluate` (validation gate) → `modeling.fairness` (bias gate) → `registry.promote` → `scoring.run` (only after a promotion, once scoring is merged) |
| Outcome | **deployed** (promoted) · **kept** (a gate failed or not better than production) · **deferred** · **skipped** · **failed** (a step crashed, exit code 1) |
| Record | `reports/retraining/<period>/retrain.json`, one line in `reports/retraining/history.jsonl` |
| Alerts | Slack / email (`utils.alerts`, from `.env`): triggered, deployed, kept, deferred, failed |

Settings: `params.yaml → retraining`. Hiral's workflow runs it after monitoring and redeploys the API when the
outcome is `deployed`.

## LLM retrain guards (`nsh_pipeline.retraining.llm_guards`, Hiral)

When the LLM monitor says `retrain: true`, monitor-and-retrain step 4 first checks `params.yaml → llm_retraining`:
no job within `cooldown_days` (7) of the last one, at most `max_runs_per_week` (1), and at least
`min_new_golden_questions` new golden questions since the last job (0 while the golden set is fixed). A failed
guard → **blocked** + email; otherwise the job is submitted when there is GPU quota, else **deferred** + email.
Every decision is one line in `gs://nsh-capstone-hiral-vertex/state/retraining/llm_history.jsonl`; only
`submitted` jobs count for the cooldown and the weekly limit. `force` on a manual run overrides the guards.

```bash
python -m nsh_pipeline.retraining.llm_guards check --history reports/retraining/llm_history.jsonl
```

## Tests
`tests/retraining/` (fake pipeline): skipped, deployed, kept (not better, and each failed gate), failed,
deferred (labels, cooldown, weekly limit), forced runs, scoring only after a promotion, dry run, CLI.
