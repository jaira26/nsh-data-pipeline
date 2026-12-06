# Monitoring

Two monthly monitors each write a `decision.json` with `retrain` and readable `reasons`. Code:
`src/nsh_pipeline/monitoring/`.

| Monitor | Command | Output | Read by |
|---|---|---|---|
| LLM (NL2SQL) | `python -m nsh_pipeline.monitoring.run --period 2025-05` | `reports/monitoring/<period>/decision.json` | Hiral's monitor-and-retrain workflow |
| Denial model | `python -m nsh_pipeline.monitoring.denial --period 2025-05` | `reports/monitoring/denial/<period>/decision.json` | Kalpan's `retraining.run` |

**Common options:**
- `--scenario <name>` rehearses a drift scenario. Scenarios change the month in memory and never change the
  warehouse or the feed.
- `--out-dir` writes somewhere else.

**Exit codes:** both commands exit 0 whenever `decision.json` is written, including when it says retrain, and 2
when the run cannot start. Workflows must branch on `retrain` in the file, never on the exit code (decision 130).
One exception: when the month's data lacks a denial-model feature, `monitoring.denial` writes a `schema_error`
decision (with `retrain: false`) and still exits 2, so the workflow stops and someone fixes the feed (decision 139).

Every drift statistic that drives a decision is computed with scipy (`monitoring/stats.py`). The Evidently HTML
report next to each `decision.json` (`evidently_data_drift.html`) is for people:
- If Evidently fails, `data_drift.evidently_report` is `"unavailable"` with `evidently_reason`, a warning is
  logged, and the decision is unchanged.
- Telemetry is off.
- A pandas-3 compatibility shim is installed only when the pandas attribute Evidently needs is actually missing
  (decision 109).

## LLM monitor (`monitoring.run`)

| Check | How | Retrain when (`monitoring.llm`) |
|---|---|---|
| Accuracy decay | The model is re-scored on the golden `eval_split` through the month's connection and compared with the same model on the unchanged warehouse, or with `--baseline eval.json`. | Execution or plan accuracy falls more than 5 points. |
| Data drift | Each monitored column (`data_drift.columns`: 5 `swipes_view` columns) is compared, for the month, with the **production model's training window**: KS for numbers, chi-square for categories, at p < 0.05. The window comes from the model card's `train_window` / `trained_through`, otherwise from `monitoring.reference_through` (2025-02). The same tests against the 3 months before the month are reported in `data_drift.rolling` and never retrain. | More than 30% of the monitored columns drifted. |
| Schema drift | The connection's governed views (`DESCRIBE`) are compared with the semantic layer YAML: missing views, missing or added columns, type changes. | Any difference (`schema_drift_retrains`). |
| Question drift | Each question in the month's log is matched to the domain whose semantic-layer vocabulary it fits best, or to `uncovered`. The JS distance of that domain mix from the golden questions' mix is measured. | JS > 0.20, or more than 10% of questions uncovered. |

**Where the month's questions come from:** in production, the API audit log is passed as `--questions-log` (jsonl
with a `question` field). Without it, a seeded sample of 60 golden questions is used, drawn from each domain in proportion to
the golden set (decision 155), so a quiet month stays quiet; that fallback is for offline runs only.

Why a training-window reference (decision 131): a rolling reference moves with the data, so slow drift never shows
month on month. In the test, amounts rise 1.5 USD and Dental gains 1.5 points every month. The rolling check never
fires, and the training-window check flags every month from the fifth month on.

## Denial monitor (`monitoring.denial`)

**Inputs:**
- the monthly feed (`data_feed.out_dir`);
- the phase-2 training split (`training_data.out_dir`);
- the production model (`model.models_dir/best`), with its version from `--model-version`, else the registry's
  production record.

| Check | How | Retrain when (`monitoring.denial`) |
|---|---|---|
| Data drift | The month's swipes, featurised as known on its last day, are compared with the **train split**. For the 5 numeric features: PSI on 10 train-quantile bins, and KS. For the 7 categorical features: chi-square and Jensen-Shannon. A numeric feature drifted when PSI > 0.20, or KS p < 0.01 with statistic > 0.10. A categorical feature drifted when chi-square p < 0.01 and JS > 0.10. `service_month` is reported but not counted, because it is constant within one month. | Any counted numeric feature has PSI ≥ 0.25, or the drifted share is ≥ 0.25. PSI from 0.10 to 0.25 adds a `"Warning: ..."` reason that does not retrain. |
| Performance | Counts only labels with `label_available_date <= as_of` (the month's last day), for swipes of this month and the one before (`performance_months: 2`). Labels arrive 30 days after the swipe, so a month's own swipes are hardly labelled yet. PR-AUC, recall, precision and F1 are computed at the production threshold. | PR-AUC more than 0.05 below the model's own test-split PR-AUC (the main trigger), or below the safety minimum 0.10. |
| Labels | Fewer than `min_labels` (500) available labels gives `decision_type: drift_only`. | Performance metrics are null and only drift can retrain; a note says why. |
| Feature schema | Every `FEATURE_COLUMNS` feature must be present in the month's data and non-null on at least one of the month's swipes. | Never. A missing or empty feature gives `status` and `decision_type` `schema_error`, `retrain: false`, one reason naming the columns, a `schema_error` block (`missing_columns`, `empty_columns`, `expected_features`) and exit code 2. |

The decision keeps every key the PR #36 trigger read: `period`, `model_version`, `retrain`, `reasons` and
`performance.labels_available` (an int).

## Scenarios (`params.yaml` → `stream.scenarios`)

| Scenario | What changes | Expected decision |
|---|---|---|
| `baseline` | Nothing. | No retrain from either monitor. |
| `data_shift` | `amount_usd` × 1.8 and +25 points of swipes moved to Dental, for the month only. | LLM: data drift (2 of 5 columns). Denial: severe PSI on `amount_usd`. |
| `schema_change` | `swipes_view.service_category` renamed to `expense_category`; `tickets_view_qs.sla_breached` dropped (in an in-memory copy of the views). | LLM: schema drift, plus accuracy decay where golden SQL uses those columns. |
| `question_drift` | Half of the month's questions are about domains outside the semantic layer. | LLM: question drift. |
| `late_labels` | 60% of labels arrive 45 days later. | Denial: drift-only (fewer than 500 labels), no retrain. |
| `concept_drift` | Same features; Dental denials become rare and Medical takes Dental's former rate. | Denial: PR-AUC drop. |

## Evidence in this PR (2025-05)

`dvc pull` could not check out the data-v2.0 outputs, so the evidence uses data generated by the repository's
generator. LLM monitoring used 12 clients × 40 members over 12 months, with the golden questions built on that
warehouse. Denial monitoring used 80 clients × 100 members, the latest-window training split through 2025-03 and
the stub logistic regression trained on it.

| Scenario | LLM retrain | LLM reasons | Denial | Denial reasons |
|---|---|---|---|---|
| baseline | no | none | full, no retrain | none (929 labels, PR-AUC 0.178 vs 0.174) |
| data_shift | yes | data drift: amount_usd, service_category (40% > 30%) | full, **retrain** | severe drift: amount_usd PSI 0.30 |
| schema_change | yes | accuracy −12.5 points; 2 columns missing, 1 added | full, no retrain | none |
| question_drift | yes | JS 0.49, 33% uncovered | full, no retrain | none |
| late_labels | no | none | drift-only, no retrain | none (362 labels < 500) |
| concept_drift | no | none | full, **retrain** | PR-AUC fell 0.06 (0.17 → 0.11) |

An example Evidently report from these runs is at
`reports/monitoring/scenarios/data_shift/2025-05/evidently_data_drift.html` (git-ignored).

**Caveat on the denial numbers:** the stub model scores only about 0.17 PR-AUC on its test split. The generated
data carries little signal: every model family scores about 0.17–0.22 at an 8% positive rate. The thresholds are
meant for the production model, and the drop trigger adapts to whichever model is in production.
