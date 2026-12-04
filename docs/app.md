# Reporting app (final phase)

Owner: Het Prajapati · Task assigner v3, assignment 4 (task 3) · Code: `src/nsh_pipeline/ui/` (pages),
`src/nsh_pipeline/api/reports.py` (saved and scheduled reports) · Theme: `.streamlit/config.toml`

The app the users of the platform work in: ask a question, read the answer, export it, save it as a report,
schedule it, and (internal staff) score a swipe's denial risk. It talks only to the Ask API (`docs/api.md`),
never to the database or a model directly.

```bash
streamlit run src/nsh_pipeline/ui/app.py                    # local: starts the Ask API in-process from params.yaml
ARP_PARAMS=other.yaml streamlit run src/nsh_pipeline/ui/app.py
ARP_API_URL=https://arp-api-… streamlit run src/nsh_pipeline/ui/app.py   # Cloud Run: use the deployed API
pytest tests/ui tests/api
```

Locally the API answers with the `golden` stand-in engine: the golden questions word for word, from the real
warehouse (`dvc repro build_warehouse` first). Switching `api.engine` to `nl2sql` (Kalpan's engine) changes nothing in
the app.

## Pages

| Page | Who | What it does |
|---|---|---|
| **Ask** | everyone | Question box plus the first six report types as one-click examples. Each answer is a report card: the question, a headline written from the numbers, KPI tiles or a chart, Table and SQL tabs, CSV and Excel downloads, Save report, thumbs up/down, and the provenance strip. A clarification gets a reply box that sends the conversation history; refusals and failures say why. |
| **Reports** | everyone | The 12 report types (golden questions, MLR first) to run in one click, and the user's saved reports: re-run, schedule (daily / weekly / monthly, hour in UTC, recipients) and delete. |
| **Denial risk** | roles in `api.predict_roles` (internal) | A swipe form whose choices are the categories the production model was trained on (`/predict/schema`), showing probability, decision and a meter against the threshold. Also batch scoring of a CSV with exactly the feature columns: any other column, such as a member name, is refused. |

The sidebar shows who is signed in (role and client scope) and the platform state: data version, engine and served
denial model.

## Design

An editorial "annual report" look for health-benefits finance. Warm paper (`#fbf9f4`), ink text, a double rule under
each page's masthead, **Fraunces** for headlines and figures, **Public Sans** for text and **IBM Plex Mono** for SQL
and the provenance strip.

- **Provenance strip** under every answer: "Computed by SQL on governed views · data … · engine … · prompt … · rows ·
  ms · request". It is the platform's promise made visible: every number comes from the warehouse, never from the LLM.
- **Charts** (Altair, `ui/charts.py`), following the team's dataviz rules:
  - one value axis; the API never mixes units, so the MLR report is a table;
  - categorical colours in a fixed order, blue `#2a78d6`, orange `#eb6834`, green `#1f9d74`, validated
    for colour-blind separation on the paper background (ΔE 8.7);
  - bars ranked with rounded ends and gaps, and the leading bar labelled;
  - 2px lines with ringed markers and a hover crosshair;
  - a legend only for 2+ series, and tooltips on every mark.
- **Tables** format by unit: rates as %, money as $, counts with separators.
- **Headlines** come from the API's numbers-only summary. Months read "Jul 2022"; a table over time (the MLR report)
  is summarized by its headline ratio.

## Saved and scheduled reports

- **Saving** stores the question **and the SQL** that answered it (`POST /reports`). Reports are private to their owner.
- **Re-running** (`POST /reports/{id}/run`) executes that SQL again through the engine's validated `run_sql`, so the
  numbers change only when the data does. The golden stand-in re-runs only golden SQL, for internal users.
- **Scheduling** (`POST /reports/{id}/schedule`): daily, weekly (weekday) or monthly (day 1–28) at an hour in UTC,
  emailed to the recipients.
- **Sending:** `python -m nsh_pipeline.api.reports run-due --params params.yaml` re-runs every report that is due and
  emails it: the summary and the first 25 rows in the body, the full result as a CSV attachment, plus the SQL and data
  version. It uses the same SMTP settings as the pipeline alerts; without them the email is logged instead.

## Deployment notes (Hiral)

| Piece | Cloud Run setting |
|---|---|
| App service (`arp-ui`) | `streamlit run src/nsh_pipeline/ui/app.py --server.port $PORT`, `ARP_API_URL` = the API service. The app forwards IAP's `X-Goog-Authenticated-User-Email` header to the API |
| API service (`arp-api`) | `api.trust_iap_header: true`, `REGISTRY_BACKEND=gcp` + `GCP_PROJECT_ID` (so `/predict` loads the production denial model) |
| Saved reports | `api.reports_file` locally; Firestore on Cloud Run (same five methods as `ReportStore`) |
| Schedules | Cloud Scheduler → a Cloud Run job running `python -m nsh_pipeline.api.reports run-due` (hourly), with the SMTP secrets from Secret Manager |

## Still to do (needs teammates)

- **Free-form questions and the clarify turn:** need Kalpan's engine (`api.engine: nl2sql`).
- **Brokers and clients:** need Raj's SQL validator. Until then the stand-in refuses them, because it has no tenant
  filter.
- **On Cloud Run:** Firestore storage, Cloud Scheduler and IAP sign-in (Hiral).
- **Usability check** with 5 people once the app is deployed.
