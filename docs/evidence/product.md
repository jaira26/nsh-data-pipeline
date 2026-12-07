# Product validation evidence (owner 4)

Owner: Het Prajapati · final task assigner v3 §10 ("How each owner validates their part", owner 4) · Decisions:
rows 195–196 in [decisions.md](../decisions.md). Files in [product/](product/).

The task assigner asks owner 4 to run the LLM stack, ask the 10 report types in the app, export one, save and
schedule one, `curl /predict` and `/metrics`, produce the fairness report and run `pytest tests/api tests/ui`.
This page has the output of each check. The live system on Cloud Run has its own evidence in
[deployment.md](../deployment.md#evidence) (Hiral).

| Check | Result | Evidence |
|---|---|---|
| LLM stack up | `/health`: engine `nl2sql`, model `nsh-sql`, data `data-v2.0` as of 2025-06-15 | [health.json](product/health.json) |
| 10 report types in the app | **all 12 report types answered `ok`**, 1.4–6.3 s each on a laptop (Apple silicon); **11 of 12 match their golden result** | [screenshots](#the-12-report-types), [ask_12.json](product/ask_12.json) |
| Export one | MLR report to Excel: a `Result` sheet with 6 rows and an `About` sheet (question, summary, SQL, row count, data version, model, prompt version, request ID, export time) | [step1_export.png](product/step1_export.png), [export_mlr.xlsx](product/export_mlr.xlsx) |
| Save and schedule one | saved as "MLR H1 2025 (evidence)", scheduled every Monday at 07:00 UTC; All reports shows "next run Mon 7 Dec, 07:00 UTC" | [step2](product/step2_save.png) → [step6](product/step6_gallery.png) |
| Scheduled-report email | `run-due` at the first scheduled time re-ran the saved SQL and wrote the email (table, question, SQL, data version). It was logged, not sent: SMTP was switched off for this run. A second run at the same time found nothing due | [run_due.txt](product/run_due.txt) |
| `curl /predict` | HTTP 200 in 32 ms, 2 swipes scored at threshold 0.549; as a broker: HTTP 403 "Denial-risk scores are not available for your role" | [predict.txt](product/predict.txt), [predict_broker.txt](product/predict_broker.txt) |
| `curl /metrics` | Prometheus counters: `/ask` requests by status, latency histogram, cache hits, `/predict` requests by outcome (`ok`, `forbidden`) | [metrics.txt](product/metrics.txt) |
| Audit log | one JSON line per answer: user, role, question, status, SQL, row count, model, latency, and never row values | [audit_sample.jsonl](product/audit_sample.jsonl) |
| Fairness report | **the fine-tuned model passes the fairness gate** on the test split: 79% execution accuracy, largest gap 14.9 pts (long phrasing), just under the 15-pt limit | [reports/fairness/finetuned/](../../reports/fairness/finetuned/fairness.md), [below](#fairness-on-the-fine-tuned-model) |
| `pytest tests/api tests/ui` | 134 passed | (run on this branch) |
| Usability results (5 people) | **not done yet** | |
| Replication guide followed by someone else | **not done yet** | |

## How this run differs from the task list (decision 196)

- **Native processes instead of `docker compose -f docker-compose.llm.yaml up`.** This machine has no `gcloud`,
  so it cannot pull Kalpan's fine-tuned GGUF or the production denial model from the registry. The Ollama image
  alone is 2.9 GB on Apple silicon. The run copies what the compose file does: Ollama serves the model as
  `nsh-sql`, and the API runs with `api.engine: nl2sql` in a copy of `params.yaml`. Ollama and the API ran as
  local processes, and the app talked to the API over HTTP (`ARP_API_URL`), as on Cloud Run.
- **Base `qwen2.5-coder:1.5b`, not the fine-tuned model.** The fine-tuned model (`v20261207-004247-ceccbc2`,
  decision 192) only runs on `arp-llm`. Its numbers are in the fairness section below and in decision 192.
- **A local denial model.** Logistic regression retrained on data-v2.0 with the same module commands as
  `dvc.yaml` (2 Optuna trials). It picked the same threshold as production, 0.549 (test ROC-AUC 0.72,
  PR-AUC 0.25). Production is `v20261204-182504-fa01231` in the GCP registry.
- **A local warehouse.** The checkout's warehouse predates `swipe_risk` (#52), so the warehouse, the swipe scores
  and the golden questions were rebuilt into a scratch folder with the `dvc.yaml` commands. Nothing under
  `data/` and no `dvc.lock` changed.
- **The email was logged, not sent.** The live system sends it from the `arp-reports` job
  ([deployment.md](../deployment.md#saved-reports-feedback-and-scheduled-emails)).
- **The app screenshots show "From cache".** The 12 questions were first asked through `POST /ask`
  ([ask_12.json](product/ask_12.json)), then in the app, and the API caches `ok` answers for an hour. The times
  in the table are from the first ask.

## The 12 report types

Asked as the internal analyst, all clients. "Matches golden" compares the returned rows with the golden question's
expected result, using the eval runner's comparison (`evals.compare.compare_results`).

**This is a demo check, not an accuracy measure.** All twelve are dev or validation questions, which the
engine can use as few-shot examples. Accuracy is measured on the held-out test split: 79% for the fine-tuned
model (below). Report type 5 was reworded in #71 ("for each" instead of "by"), so it is scored against q027.

| # | Report type | Golden question | Status | Rows | Views | Seconds | Matches golden |
|---|---|---|---|---:|---|---:|---|
| 1 | Monthly MLR report | q185 (dev) | `ok` | 6 | pmpm_monthly | 6.3 | yes |
| 2 | Medical loss ratio by state | q009 (dev) | `ok` | 10 | pmpm_monthly, clients_view | 3.0 | yes |
| 3 | Swipe denial rate by service category | q002 (dev) | `ok` | 4 | swipe_risk | 2.1 | **no** |
| 4 | Swipe denial rate by month | q025 (dev) | `ok` | 36 | swipes_view | 1.7 | yes |
| 5 | Substantiation rate by service category | q027 (validation) | `ok` | 4 | swipes_view | 1.4 | yes |
| 6 | Open claims by aging bucket | q085 (dev) | `ok` | 3 | claims_aging | 2.0 | yes |
| 7 | Ticket SLA breach rate by priority | q115 (dev) | `ok` | 3 | tickets_view_qs | 1.6 | yes |
| 8 | Admin fee revenue by month | q008 (validation) | `ok` | 6 | book_of_business | 2.4 | yes |
| 9 | Monthly premium by carrier | q056 (validation) | `ok` | 5 | member_benefits_view | 2.0 | yes |
| 10 | Enrolled members by coverage tier | q005 (dev) | `ok` | 5 | members_view | 1.9 | yes |
| 11 | Claims per member per month | q174 (dev) | `ok` | 36 | pmpm_monthly | 2.3 | yes |
| 12 | Premium billed by group size | q146 (dev) | `ok` | 6 | book_of_business | 1.7 | yes |

**The miss (3).** The base model averaged the denial model's *predicted* probability from `swipe_risk` (37–61% by
category) instead of the *actual* denial rate in `swipes_view` (6.7–17.3%). The guard accepted it because the
query is safe: a governed view, read-only, no PHI. The answer looks plausible and is wrong. This is the kind of
error the eval gate measures, and why the trust panel shows the views and the SQL. It also shows that `ok` means
"answered and safe", not "correct".

**Hazards shown as designed.** The MLR report's June claims are low (MLR 4.6% against 9–10% earlier) because the
last 30 days are provisional. The trust panel says so ("Data hazard: includes dates after 2025-05-16"), and the
confidence drops to Medium.

<details><summary>Screenshots of the 12 reports (pipeline, generated SQL with the guard's checks, report, trust panel)</summary>

| | |
|---|---|
| ![1 Monthly MLR report](product/report_01.png) | ![2 Medical loss ratio by state](product/report_02.png) |
| ![3 Swipe denial rate by service category](product/report_03.png) | ![4 Swipe denial rate by month](product/report_04.png) |
| ![5 Substantiation rate by service category](product/report_05.png) | ![6 Open claims by aging bucket](product/report_06.png) |
| ![7 Ticket SLA breach rate by priority](product/report_07.png) | ![8 Admin fee revenue by month](product/report_08.png) |
| ![9 Monthly premium by carrier](product/report_09.png) | ![10 Enrolled members by coverage tier](product/report_10.png) |
| ![11 Claims per member per month](product/report_11.png) | ![12 Premium billed by group size](product/report_12.png) |

</details>

<details><summary>Export, save, schedule (6 screenshots)</summary>

| | |
|---|---|
| ![Export menu](product/step1_export.png) | ![Save as recipe, with a name](product/step2_save.png) |
| ![Saved](product/step3_saved.png) | ![Schedule dialog](product/step4_schedule.png) |
| ![Schedule saved](product/step5_scheduled.png) | ![All reports with the recipe and its next run](product/step6_gallery.png) |

</details>

## Fairness on the fine-tuned model

The LLM fine-tune workflow ran `python -m nsh_pipeline.fairness.run --model nl2sql` on Kalpan's fine-tuned model
in [run 47717375911](https://github.com/jaira26/nsh-data-pipeline/actions/runs/47717375911). The run uploaded
`fairness.json`, which is copied to
[reports/fairness/finetuned/fairness.json](../../reports/fairness/finetuned/fairness.json). The Markdown next to it
is rendered from that file with `fairness.report.markdown` (decision 195).

- **Gate passed**: no slice is flagged, so no extra fine-tuning pairs are requested.
- 43 test questions, 111 answers with the role re-asks: 79% execution accuracy, 56% plan accuracy.
- **Closest to the limit**: long questions, 71% against 86% for short ones (14.9 pts, p = 0.20), then billing and
  eligibility, 67% against 81% (14.4 pts each, p = 0.37). Long phrasing overlaps difficulty (11 of 21 long
  questions are hard, against 3 of 22 short ones). The next fine-tune should add pairs for these slices first.
- **No role gap**: broker and client 88%, internal 85%, on the 34 questions every user can answer.
- **Client segments still cannot be judged** (state 3 questions, group size 1, VIP 1), so the requests for more
  golden questions stand (owner 1).
- The run did not upload `results.jsonl`, so the individual answers are not available. Adding it to the
  workflow's upload step would keep them next to `fairness.json`.

## Reproduce

The local run in this page, from a checkout with data-v2.0 under `data/`:

```bash
ollama serve &                                       # the native Ollama, http://localhost:11434
ollama pull qwen2.5-coder:1.5b && ollama cp qwen2.5-coder:1.5b nsh-sql
# a copy of params.yaml with api.engine: nl2sql and llm.model: nsh-sql (as docker-compose.llm.yaml does)
python -m nsh_pipeline.api.app --params params.llm.yaml --port 8090 &
ARP_API_URL=http://localhost:8090 streamlit run src/nsh_pipeline/ui/app.py
curl -s -X POST localhost:8090/predict -H 'Content-Type: application/json' -d @docs/evidence/product/predict_request.json
curl -s localhost:8090/metrics | grep '^nsh_'
python -m nsh_pipeline.api.reports run-due --params params.llm.yaml
```

With GCP access, run the documented stack instead:
`python -m nsh_pipeline.deploy.stage --out build/serve`, then
`LLM_MODEL_DIR=models/llm/<run> docker compose -f docker-compose.llm.yaml up --build`.
