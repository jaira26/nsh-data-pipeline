# Text-to-SQL engine (`nsh_pipeline.nl2sql`)

Final phase, Kalpan. A plain-English question becomes one validated, read-only SQL query over the governed
DuckDB views, and the result comes back with everything the app shows (SQL, table, guard verdict, model,
latency). The API uses it with `params.yaml → api.engine: nl2sql`.

```bash
python -m nsh_pipeline.nl2sql.ask "What is the swipe denial rate by service category?" --role internal
python -m nsh_pipeline.nl2sql.ask "Swipes per month" --role broker --client-ids C001 --json
```
Needs the warehouse (`dvc repro build_warehouse`) and a model in Ollama (`ollama pull qwen2.5-coder:7b`, or the
fine-tuned `nsh-sql-ft`). `LLM_BASE_URL` / `LLM_MODEL` override `params.yaml → llm` (Cloud Run).

## How a question is answered

| Step | What happens | Module |
|---|---|---|
| 1. Views | The views the question needs, from view/column/metric names and the glossary (a glossary term counts most); PHI columns never appear in the schema text | `schema` |
| 2. Prompt | Versioned prompt (`p1`): rules, schema, matched business terms, the 3 most similar **dev-split** golden questions as examples, the conversation so far | `prompt` |
| 3. Model | One call, temperature 0, fixed seed; the reply is one JSON object: `sql`, `clarify` or `refuse` | `llm`, `parse` |
| 4. Guard + execute | **Raj's guard** (`nsh_pipeline.guard.execute`, `params.yaml → guard`): validate, rewrite with the tenant filter, excluded organisations and LIMIT, run the rewritten SQL with a timeout on a read-only connection, then result checks (PHI and tenant scan, small-cell suppression, money units). Built-in fallback when the guard is not installed: `safety.check_sql` + per-user scoped views | `engine`, `safety` |
| 5. Repair | **One** retry with the reasons for a parse error, unknown view or column, `SELECT *` (GUARD-PARSE-001, SRC-001, COL-001, COL-002) or a database error. Writes, PHI, internal schemas, file functions and tenant violations are refused, never repaired; a timeout is not retried | `engine` |
| 6. Plan | The plan of the SQL (views, metrics, dimensions, filters, time range, order, limit) in `Answer.intent`, for Raj's plan accuracy | `plan` |
| 7. Answer | `Answer`: status, SQL generated/executed, columns, rows (`max_rows`), row count, model + digest, prompt version, guard, attempts, latency per step, tokens | `contracts` |

`run_sql(sql, user)` re-runs a saved report's SQL through the same guard and scope, without the model.

## Evaluation
`python -m nsh_pipeline.evals.run --split test --model nl2sql` (Raj's runner) loads this engine. With the golden
SQL as the model's answers, execution accuracy is 1.0 with 0 PHI and 0 tenant leaks; plan accuracy is 0.87,
because a few golden plans list `FILTER (WHERE ...)` conditions inconsistently (golden SQL matches its own plan
for 177 of 198 questions).

## For the app: pipeline and governance panels
Every `Answer` also carries what the app needs to explain an answer, with no extra lookups
(full example: `docs/examples/answer_trace.json`):

| Field | Contents | Panel |
|---|---|---|
| `steps` | Ordered trace: `understand` (views picked, glossary terms matched, examples used) → `generate` (model, attempt, action) → `validate` (guard verdict, rule ids, rewrites such as GUARD-TENANT-001 / GUARD-LIMIT-001, reasons) → `repair` (why the first SQL was rejected) → `execute` (rows, result-check notes, suppressed rows). Each step: `step`, `status`, `ms`, `detail`. Never row values | Pipeline steps |
| `guard` | Final verdict, reasons, notes (provisional data, suppressed cells, money units), rule ids, suppressed rows | Trust & governance |
| `definitions` | `metrics` (label, description, unit, view, SQL), `views` (description, grain, domain), `terms` (glossary terms the question matched, with definitions) | Definitions next to the numbers |
| `intent` | The SQL's plan (views, metrics, dimensions, filters, time range, order, limit) and latency per step | Pipeline steps |

The API passes engine fields through by name (`api/engine.py → EngineAnswer`), so `steps`, `definitions` and
`guard` reach the app once they are added to `EngineAnswer` and `AskResponse`.

## Statuses
`ok` · `clarify` (one short question back) · `refused` (with reasons) · `failed` (LLM down, or no valid SQL after
the repair). The audit line (`Answer.audit()`) never contains row values.

## Tests
`tests/nl2sql/` (offline, fake LLM, sample warehouse): parsing, prompt format, view retrieval, every guard rule,
tenant scope for every view, all statuses, repair, row cap, dev-only few-shot, saved reports, the API contract;
with Raj's guard: rewrite, refusals without repair, repairs, tenant filter, timeouts, plan extraction.
