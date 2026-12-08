# Ask API (final phase)

Owner: Het Prajapati · Task assigner v3, section 4.4 and assignment 4 · Code: `src/nsh_pipeline/api/` · Settings:
`params.yaml → api`

The API between the Streamlit app (and any other client) and the platform. A question becomes an answer with SQL,
table, chart spec and summary; a swipe becomes a denial-risk score. Every request is tied to a signed-in user and
writes one audit line.

```bash
python -m nsh_pipeline.api.app --params params.yaml --port 8080      # http://127.0.0.1:8080/docs (OpenAPI)
pytest tests/api
```

## Who is asking: identity and roles

| | Local | Cloud Run (behind Identity-Aware Proxy) |
|---|---|---|
| Identity | `X-Dev-User: <email>` if sent (the app's "View as"), else `api.dev_user` | IAP's `X-Goog-Authenticated-User-Email: accounts.google.com:<email>` (`api.trust_iap_header: true`); `X-Dev-User` is ignored |
| Role | `api.users[<email>].role` | same |

Roles are assigned server-side, never by the request: **internal** (all clients), **broker** and **client** (only
their `client_ids`). Not signed in → 401; signed in without a role → 403. The API passes the user's role and client
scope to the engine; tenant filtering is enforced after the LLM by the SQL validator (Raj).

## Engines behind /ask

| `api.engine` | What answers | Use |
|---|---|---|
| `nl2sql` | Kalpan's fine-tuned engine (`nsh_pipeline.nl2sql.engine.ask`, section 4.2) | the product, once merged |
| `golden` | the golden question's SQL run on the read-only warehouse through Raj's guard (`guard.execute`: tenant filter, row cap, result checks) | building and demoing the app before the LLM exists, for every role (decision 146); without the semantic layer it falls back to internal users only |
| `fake` | canned answers | tests (offline) |

The API reads the engine's answer by field name (Kalpan's `Answer`), so swapping the engine changes nothing else.
On data-v2.0 the `golden` engine answers all 198 golden questions; 193 get a chart (91 metric, 78 bar, 24 line) and
5 are tables (mixed units, two categories, 60 clients, the MLR report).

## POST /ask

Request:

```json
{"question": "What is the swipe denial rate for each service category?", "history": []}
```

`history` (optional, at most 10 turns of `{"role": "user" | "assistant", "content": ...}`) answers a clarifying
question or carries a **follow-up** (decision 199). For a follow-up the app sends the first question with every
follow-up after it as `question` ("What is the medical loss ratio by client type? Follow-up: split it by month") and
the previous exchange as `history`: the previous question, then the previous SQL in the model's reply format
(`{"action": "sql", "views": [...], "sql": "..."}`), so the model edits that query.

Response (`status: ok`):

```json
{
  "request_id": "5f1c2a9e0b7d4c3e8a6f1d2b3c4e5f60",
  "question": "What is the swipe denial rate for each service category?",
  "status": "ok",
  "clarification": null,
  "sql": "SELECT service_category, AVG(CASE WHEN status = 'Denied' THEN 1.0 ELSE 0.0 END) AS denial_rate FROM swipes_view GROUP BY service_category ORDER BY service_category",
  "columns": ["service_category", "denial_rate"],
  "rows": [["Dental", 0.173], ["Drugs & Medicine", 0.067], ["Medical", 0.082], ["Vision", 0.141]],
  "row_count": 4,
  "truncated": false,
  "chart": {"type": "bar", "x": "service_category", "y": ["denial_rate"], "title": "denial rate by service category"},
  "summary": "Denial rate is highest for Dental (17.3%) and lowest for Drugs & Medicine (6.7%), across 4 service category values.",
  "model": "qwen2.5-coder-7b-nsh-lora:v3",
  "model_digest": "sha256:…",
  "prompt_version": "p3",
  "data_version": "data-v2.0",
  "latency_ms": 2140.5,
  "cached": false,
  "reasons": [],
  "error": null,
  "engine": "nl2sql",
  "data_as_of": "2025-06-15",
  "views": ["swipes_view"],
  "measures": [{"column": "denial_rate", "expression": "AVG(CASE WHEN status = 'Denied' THEN 1.0 ELSE 0.0 END)",
                "label": "swipe denial rate", "unit": "ratio"}],
  "checks": [{"rule_id": "GUARD-STMT-001", "label": "read-only SELECT", "status": "passed", "detail": "…"},
             {"rule_id": "GUARD-TENANT-001", "label": "tenant filter injected", "status": "applied", "detail": "…"},
             {"rule_id": "RESULT-CELL-001", "label": "small cells checked", "status": "passed", "detail": "…"}],
  "notes": [],
  "suppressed_rows": 0,
  "attempts": 1,
  "steps": [{"name": "Understand", "status": "done", "ms": null}, {"name": "Plan", "status": "done", "ms": null},
            {"name": "Generate SQL", "status": "done", "ms": 1830.2}, {"name": "Validate", "status": "done", "ms": 4.1},
            {"name": "Execute", "status": "done", "ms": 35.0}, {"name": "Visualize", "status": "done", "ms": null},
            {"name": "Narrate", "status": "done", "ms": null}],
  "confidence": "high",
  "confidence_reasons": ["every check passed on the first attempt"],
  "trace": [{"step": "understand", "status": "done", "ms": 0.0,
             "detail": {"views": ["swipes_view", "claims_view"], "glossary_terms": ["denial rate"], "examples": 3}},
            {"step": "generate", "status": "done", "ms": 1830.2, "detail": {"attempt": 1, "model": "nsh-sql", "action": "sql"}},
            {"step": "validate", "status": "pass", "ms": 0.0, "detail": {"source": "nsh_pipeline.guard", "rule_ids": ["GUARD-LIMIT-001"]}},
            {"step": "execute", "status": "done", "ms": 35.0, "detail": {"rows": 4}}],
  "plan": {"views": ["swipes_view"], "metrics": ["denial_rate"], "dimensions": ["service_category"], "filters": [],
           "time_range": null, "order_by": ["service_category asc"], "limit": null},
  "definitions": {"metrics": [{"name": "denial_rate", "label": "swipe denial rate", "description": "…", "unit": "ratio",
                               "view": "swipes_view", "sql": "…"}],
                  "views": [{"name": "swipes_view", "description": "…", "grain": "one row per swipe", "domain": "cards"}],
                  "terms": [{"term": "denial rate", "definition": "…", "maps_to": "swipes_view.denial_rate"}]}
}
```

**Provenance** (`api/provenance.py`, decision 146) is read from the SQL and the guard's result, never from the LLM;
the app's pipeline card and "Trust & governance" panel draw it:

| Field | Meaning |
|---|---|
| `engine`, `data_as_of` | the engine that answered; the warehouse's as-of date |
| `views` | governed views the SQL reads, in order of first use (CTEs excluded) |
| `measures` | each computed output column, its SQL expression (resolved through CTEs) and the metric's label and unit |
| `checks` | one pill per guard check: `passed`, `applied` (a rewrite: tenant filter, excluded orgs, row cap), `warning` (a result check), `blocked`; `detail` is the rule's summary. The fake engine has none |
| `notes`, `suppressed_rows` | the guard's warnings and the small-cell rows it hid |
| `steps` | the seven pipeline steps, each `done`, `stopped` (needs the user: clarify), `failed` or `skipped`, with the engine's latencies |
| `confidence`, `confidence_reasons` | `high` or `medium` by a fixed rule on the checks (decision 147); null unless `ok` |
| `trace` | the engine's own step log, in order (Kalpan's `Answer.steps`): `understand` (views offered, glossary terms, few-shot examples), `generate` (attempt, model, action, or the error), `repair` (why), `validate` (`pass` / `block`, rules, reasons), `execute` (rows, notes, error). A step repeats when an attempt is repaired. Empty for engines that do not log steps (golden, fake) (decision 198) |
| `plan` | what the executed SQL does, read from the SQL (`nl2sql/plan.py`): views, metrics, dimensions, filters, time range, sort, limit. From the engine's intent, else read from the SQL with the semantic layer; null when neither works |
| `definitions` | the semantic-layer `metrics`, `views` and glossary `terms` behind the answer (the engine's `Answer.definitions`, else looked up from the plan and the question) |

Other statuses (same fields; no rows, chart `none`, no summary):

| `status` | Filled | Example |
|---|---|---|
| `clarify` | `clarification` | `"Best by which metric: denial rate or volume?"` |
| `refused` | `reasons` | `["the question asks for member SSNs (PHI)"]` |
| `failed` | `error` | `"SQL did not run after one repair"`; an engine crash is `"The engine failed; the error is logged."` |

- **Chart** (`chart.type`), chosen from the result's shape: `metric` (one row), `line` (a time column and 1–3 numbers
  of one unit), `bar` (one category, one number, ≤ 30 rows), `grouped_bar` (one category, 2–3 numbers of one unit),
  `table` (anything else), `none` (no rows). Numbers of different units (rate, money, count) never share an axis.
- **Summary**: a template filled from the result. The numbers-in-text check rejects any summary that quotes a number
  not in the table; it then falls back to the row count. The LLM never writes numbers.
- **Rows** are capped at `api.max_rows`; `row_count` keeps the full count and `truncated` says so.
- **Cache**: `ok` answers are reused for the same normalized question, role, client scope, engine and data version
  for `api.cache_ttl_seconds` (`cached: true`, new `request_id`). Questions with history are never cached.

## POST /predict

The production swipe-denial model (phase 2) as a service. Only roles in `api.predict_roles` (default: internal) get
scores; others get 403. The input is exactly the model's `FEATURE_COLUMNS`. Any other field, such as a member name
or id, is rejected (422), so a risk score is never returned next to a member's identity.

```json
{"instances": [{"amount_usd": 120.0, "plan_deductible": 3000.0, "tenure_days": 90, "prior_denials_90d": 1,
                "service_month": 6, "service_category": "Dental", "coverage_tier": "EE", "carrier": "Aetna",
                "age_band": "26-34", "group_size_bucket": "10-24", "state": "CA", "is_debit_card": true}]}
```

```json
{"model_version": "v20261204-174812-d665dfd", "model_name": "logistic_regression", "threshold": 0.4312,
 "predictions": [{"denial_probability": 0.512731, "predicted_denied": true}]}
```

- **Which model:** the registry's production version (`registry/production.json` locally, GCP Artifact Registry on
  Cloud Run). The bundle is fetched and unpacked at startup. The threshold is the production record's (chosen on
  validation with `model_validation.threshold_method`), else the bundle's `bias.json`.
  `api.denial_model_dir` serves a local model folder instead.
- No production model → 503; more than `api.predict_max_instances` swipes → 413.

## POST /feedback

```json
{"request_id": "5f1c2a9e0b7d4c3e8a6f1d2b3c4e5f60", "rating": "down", "comment": "wrong month"}
```
→ `{"status": "recorded", "request_id": "5f1c2a9e…"}`. Stored with the user and role (`api.feedback_file` locally;
Firestore collection `feedback` on Cloud Run).

## GET /health and GET /metrics

```json
{"status": "ok", "engine": "nl2sql", "data_version": "data-v2.0", "data_as_of": "2025-06-15",
 "denial_model": {"version": "v20261204-174812-d665dfd", "model_name": "logistic_regression", "threshold": 0.4312,
                  "source": "registry:gcp"}}
```

`/metrics` is the Prometheus text format: `nsh_ask_requests_total{status}`, `nsh_ask_latency_seconds` (histogram),
`nsh_ask_cache_hits_total`, `nsh_predict_requests_total{outcome}`, `nsh_predict_instances_total`,
`nsh_feedback_total{rating}`.

## Audit line

One JSON line per `/ask`, `/predict` and `/feedback` on the `nsh_pipeline.audit` logger (stdout; Cloud Logging parses
it). Result values never appear in it.

```json
{"timestamp": "2026-12-04T17:55:02.311+00:00", "event": "ask", "request_id": "5f1c2a9e…",
 "user_id": "analyst@example.com", "role": "internal", "question": "What is the swipe denial rate for each service category?",
 "status": "ok", "sql_executed": "SELECT service_category, …", "row_count": 4, "model": "qwen2.5-coder-7b-nsh-lora:v3",
 "prompt_version": "p3", "latency_ms": 2140.5}
```

## Saved reports (implemented: see docs/app.md)

| Endpoint | Body | Returns |
|---|---|---|
| `GET /reports/templates` | – | the report types (`api.report_templates`: 12 golden questions, the MLR report first) |
| `GET /reports` | – | the caller's saved reports (private to their owner), each with `schedule` and `next_run_at` |
| `POST /reports` | `{"name", "question", "sql", "chart"}` | the saved report (201) |
| `POST /reports/{id}/run` | – | an `/ask`-shaped answer: the saved SQL re-executed through the engine's validated `run_sql` |
| `POST /reports/{id}/schedule` | `{"frequency": "daily"\|"weekly"\|"monthly", "hour_utc", "weekday", "day", "recipients"}`, or no body to unschedule | the report |
| `DELETE /reports/{id}` | – | 204 |

Someone else's report answers 404. Scheduled runs: `python -m nsh_pipeline.api.reports run-due --params params.yaml`.

## Also

| Endpoint | Returns |
|---|---|
| `GET /whoami` | `{"user_id", "role", "client_ids", "can_predict", "clients_total", "clients_visible", "switchable_users"}`: what the app shows and which pages it offers. `switchable_users` (`{user_id, role, clients}`) lists the configured users for the local "View as" menu, and is empty when `api.trust_iap_header` is true (decision 148) |
| `GET /catalog` | the semantic layer and warehouse the app's rail and catalog page show: `views` (name, domain, description, grain, tenant/time column, `columns` with PHI flags and units, `phi_columns`), `metrics`, `glossary`, `sources` (base tables with row counts), `domains` (views and report types per domain), `phi_fields`, `clients_total`, `data_as_of`, `first_month`, `last_month` (decision 149) |
| `GET /predict/schema` | the features `/predict` accepts and, per categorical feature, the values the production model knows (`api.predict_roles` only) |

## Fairness report (same owner)

| File | Contract |
|---|---|
| `reports/fairness/fairness.json` | LLM accuracy per slice (domain, client segment: state, group size, VIP; role; phrasing), largest gap per slice, flagged slices, `passed`, and fine-tuning-pair requests for weak slices. Fields in [llm_fairness.md](llm_fairness.md); example in `docs/examples/fairness.json` |
