# Reporting app (final phase)

Owner: Het Prajapati · Task assigner v3, assignment 4 (task 3) · Code: `src/nsh_pipeline/ui/` · Saved and scheduled
reports: `src/nsh_pipeline/api/reports.py` · Look: `ui/theme.py` and `.streamlit/config.toml`

The app the users of the platform work in: ask a question, read the report, see what ran and how it was checked,
export it, save it as a recipe, schedule it, and (internal staff) score a swipe's denial risk. It talks only to the
Ask API (`docs/api.md`), never to the database or a model directly. Its layout and style are **NSH's design
concept** (`02-design-concept.html`, decision 144).

```bash
streamlit run src/nsh_pipeline/ui/app.py                    # local: starts the Ask API in-process from params.yaml
ARP_PARAMS=other.yaml streamlit run src/nsh_pipeline/ui/app.py
ARP_API_URL=https://arp-api-… streamlit run src/nsh_pipeline/ui/app.py   # Cloud Run: use the deployed API
pytest tests/ui tests/api
```

Locally the API answers with the `golden` stand-in engine: the golden questions word for word, from the real
warehouse (`dvc repro build_warehouse` first), every query checked by Raj's guard (decision 146). Switching
`api.engine` to `nl2sql` (Kalpan's engine) changes nothing in the app.

## Layout

| Part | What it shows |
|---|---|
| **Top bar** | Brand · **Role** (who is signed in; on local runs a "View as" list of the configured users, decision 148) · **Scope** (all clients, or the user's clients) · PHI-minimized · **Theme** (light / dark) |
| **Banner** | What the platform does, in one line |
| **Left rail** | ＋ New report · Ask anything · **Recent** (this session's last five answers with a status mark; a click shows one again without asking again) · **Saved recipes** (the user's saved reports, one click re-runs them; ◷ marks a scheduled one, its next run on hover) · All reports · **Data awareness** (source tables, governed views, defined metrics, glossary terms, with counts from `/catalog`; PHI fields masked) · **Domains** (report types by domain) · Denial risk (roles in `api.predict_roles`) |
| **Centre: Ask** | Ask box with the first five report types as suggestions; while it runs, the agent pipeline with the step in progress. Then the **Agent pipeline** card (Understand → Plan → Generate SQL → Validate → Execute → Visualize → Narrate, with the engine's latencies) and its **Reasoning & generated query**: source views, formula of each computed column, chosen layout, basis (role, scope, data version and date), engine, the request ID (the answer's audit log line), the executed SQL (with the injected tenant filter for brokers and clients, and a **Copy SQL** button) and one pill per guard check. Above it, **How it got here** (`ui/story.py`, decision 198): a numbered timeline of what the platform did, read from `/ask`'s `trace`, `plan`, `definitions` and checks: the glossary terms the question matched and the views offered to the model, each attempt at the SQL (a checker block and the repair included), the calculation (measure, split, sources, period, sort), the checks, the run, why each widget was chosen, and the confidence rule. It is the system's log, not the model's own reasoning. Then the **report**: on a follow-up, a breadcrumb of the questions so far and **↩ Previous report**; title, time, narrative with its figures in bold, filter chips (client scope, data as of, rows, rank by value / A–Z, **view charts / table**: the table alone, no new query), a **follow-up box** with up to three suggestions that fit the result (only its first category, split by month or only the latest year, top 5) that asks again with the conversation (decision 199; up to 4 follow-ups in a row), KPI tiles, the composed charts, the detail grid (every row the API returned, up to `api.max_rows`; click a column to sort it), the widget kit with the widgets this report used, and thumbs up/down. A clarification gets a reply box; refusals and failures say why |
| **Centre: Gallery** | The 12 report types as cards (all, or one domain); click to run. The user's saved recipes with Run, Schedule and Delete |
| **Centre: Catalog** | The semantic layer: source tables (row counts), governed views (expandable: grain, columns, PHI flags), defined metrics (SQL and description), glossary (filterable) |
| **Centre: Denial risk** | A swipe form whose choices are the categories the production model was trained on (`/predict/schema`): probability, decision, threshold and a bullet bar. Batch scoring of a CSV with exactly the feature columns (any other column, such as a member name, is refused), with a histogram against the threshold |
| **Right: Trust & governance** | Data sources (the views read, with grain) · Access scope (role, clients visible n / total, PHI minimized · masked, row filter) · Validation (query checks n / n, result checks, attempts, validator) · Confidence (a fixed rule, decision 147, with its reasons) · hazards (guard notes, hidden small cells, the stand-in engine) · **Save as recipe** (named; the report title by default), **Schedule** (dialog), **Export** (Excel with an About sheet, CSV) · the audit note with the answer's request ID |

A footnote names the data version and date, the engine and the served denial model.

## Design

- **Tokens** are the concept's, light and dark (`theme.LIGHT`, `theme.DARK`): plane `#f9f9f7` / `#0d0d0d`, surfaces,
  ink, muted, grid; series blue `#2a78d6` and aqua `#1baf7a`; diverging blue ↔ red; reserved status colours (good,
  warning, serious, critical). System UI font at 14px, 12px card radius. The Theme button swaps the token set
  (`?theme=dark` keeps it on reload).
- **Widget kit** (`ui/widgets.py`): KPI tiles, ranked bars (dashed mean), split bars, diverging bars, donut, trend
  line (area for one series), scatter (dashed equal line), histogram, detail grid. HTML and inline SVG drawn with the
  concept's CSS variables, so every widget follows the theme and has hover titles. SVG goes through `st.markdown`
  because `st.html` strips it. The grid's column sort and the Copy SQL button are one static script
  (`theme.INTERACTIONS_JS`, decision 150) that `st.html` runs inside the element it is drawn in.
- **Layout per report** (`ui/compose.py`, decision 145) comes from the result's shape and units, so the same result
  always gets the same layout. Every tile is a returned value or a plain aggregate of them (highest, lowest, total
  only for counts and money, unweighted mean, change vs the previous period); rates are never summed. Colours of
  diverging bars and KPI changes follow fixed word lists (a falling denial rate is green, a rising one red; unknown
  measures stay neutral). A date, a category with 2–3 values and a number (e.g. MLR by client type and month) is drawn
  as one line per category with each one's latest value as a tile, and summarized at the latest period; with more
  categories than series colours it gets the table (decision 200).
- **Formatting** by unit: rates as %, money as $, counts with separators, months as "Jan 2025"; labels read
  "Claims paid ($)", "Premium PMPM".
- **Streamlit's own widgets** (buttons, inputs, selects, popovers, the schedule dialog, toasts) are restyled to the
  concept in both themes; its header and sidebar are hidden. The shell is a 236px rail, the report, and a 300px panel,
  stacking below 1180px.

## Saved and scheduled reports

- **Saving** stores the question **and the SQL** that answered it (`POST /reports`). Reports are private to their owner.
- **Re-running** (`POST /reports/{id}/run`) executes that SQL again through the engine's validated `run_sql`, so the
  numbers change only when the data does. With the guard, the golden stand-in re-runs any validated SQL for every role.
- **Scheduling** (`POST /reports/{id}/schedule`): daily, weekly (weekday) or monthly (day 1–28) at an hour in UTC,
  emailed to the recipients. The next run (`next_run_at`) shows on the recipe's card in All reports, in the rail's
  tooltip and in the schedule dialog.
- **Sending:** `python -m nsh_pipeline.api.reports run-due --params params.yaml` re-runs every report that is due and
  emails it: the summary and the first 25 rows in the body, the full result as a CSV attachment, plus the SQL and data
  version. It uses the same SMTP settings as the pipeline alerts; without them the email is logged instead.

## Deployment notes (Hiral)

| Piece | Cloud Run setting |
|---|---|
| App service (`arp-ui`) | Private Cloud Run service from the API's image, `streamlit run src/nsh_pipeline/ui/app.py` (`deploy/ui_deploy.sh`, decision 191). `ARP_API_URL` = the API service, `ARP_API_AUTH=google`: every call carries a Google ID token from the app's identity `arp-ui-run` (audience `arp-api`). Open it with `gcloud run services proxy arp-ui --region us-east1`. Once IAP is in front, the app also forwards IAP's `X-Goog-Authenticated-User-Email` header |
| API service (`arp-api`) | Running on Cloud Run ([deployment.md](deployment.md)). The production denial model is baked into the image (`REGISTRY_BACKEND=local`), so `/predict` needs no registry access. `api.trust_iap_header: true` once Identity-Aware Proxy is in front of the service (until then it stays false) |
| Saved reports | `api.reports_file` locally; Firestore on Cloud Run (`api/firestore.py`, same methods as `ReportStore`; [deployment.md](deployment.md)) |
| Schedules | Cloud Scheduler `arp-reports` → Cloud Run job `arp-reports` running `python -m nsh_pipeline.api.reports run-due` every hour at :05 UTC, SMTP password from Secret Manager (live) |

## Still to do (needs teammates)

- **Free-form questions and the clarify turn:** need Kalpan's engine (`api.engine: nl2sql`).
- **On Cloud Run:** the app runs as `arp-ui` (private; demo day: `deploy/demo_day.sh on`). IAP sign-in is still
  deferred (decision 174), so the role switch stays on. Firestore storage and Cloud Scheduler are live.
- **Usability check** with 5 people once the app is deployed.
