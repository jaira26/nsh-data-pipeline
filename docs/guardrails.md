# Guardrails

Every SQL statement, whether a model wrote it or a saved report is re-running it, should reach the warehouse only
through `nsh_pipeline.guard.execute`. Nothing in this module calls a model, so it runs the same offline, in CI and
in production.

```python
from nsh_pipeline.guard.execute import execute
from nsh_pipeline.guard.sql import validate

verdict = validate(sql, user, layer)          # Verdict{ok, sql_safe, reasons, rule_ids}; no database needed
result = execute(sql, user, layer, con)       # GuardedResult{status: ok|refused|clarify|failed, columns, rows,
                                              #   findings, reasons, notes, rule_ids, sql_executed, ...}
```

`user` is any object with `role` (`internal`, `broker` or `client`) and `client_ids`. `layer` is
`semantic.layer.load_semantic_layer()`, and `con` is the read-only `semantic.warehouse.connect()`. JSON examples
are in [examples/verdict_ok.json](examples/verdict_ok.json) and
[examples/verdict_rejected.json](examples/verdict_rejected.json).

## What happens to a query

1. **Validate** (`guard.sql.validate`). The statement must be a single read-only SELECT over governed views and
   known columns. PHI may be used inside the query but must never reach the output or be compared to a literal. A
   client named in the query must be inside the user's scope. Each stage reports all of its problems at once, so
   the engine's single repair attempt sees every reason together.
2. **Rewrite.** For broker and client users, every governed view reference is replaced by a filtered subquery. This
   covers joins, CTEs, unions, derived tables and correlated subqueries. The query also gets a `LIMIT` of at most
   `guard.row_cap`. `sql_safe` is the rewritten SQL; it passes the validator again, so saved reports can be
   re-run.
3. **SQL hazards.** A domain trap, such as an "amount owed" computed from full-swipe fields, returns a
   clarification question and runs nothing. PMPM computed from bill lines is warned about. Dates in the last
   `provisional_days` are noted as provisional.
4. **Run, with execution limits.** A timer stops any query that runs longer than `guard.query_timeout_seconds`;
   the answer is `failed` with `RESULT-TIMEOUT-001`. At most `row_cap + 1` rows are fetched, whatever the SQL
   says. Any rows past the cap are dropped and a `RESULT-LIMIT-001` warning is added. This fetch cap is a second
   check, independent of the LIMIT rewrite.
5. **Result checks.**
   - If the result holds PHI (by column or by value pattern) or a client outside the user's scope, it is withheld.
   - Rows that count fewer than `guard.min_cell_size` (11) members are suppressed, and a note says how many.
   - Row-count, money-unit (100×), null-key and control-total problems are returned as warnings next to the
     answer.

## Rules

Every refusal, rewrite and finding carries one of these ids (`guard/rules.py`; a test fails if a reject rule has
no test). Ids are never reused: a retired rule stays in the file with `retired=True`.

| Rule | Kind | Meaning |
|---|---|---|
| `GUARD-PARSE-001` | reject | The SQL could not be parsed as DuckDB SQL. |
| `GUARD-PARSE-002` | reject | Exactly one statement is allowed (no `;`-separated batches). |
| `GUARD-STMT-001` | reject | Only a read-only SELECT is allowed. |
| `GUARD-STMT-002` | reject | Writes and DDL are not allowed. |
| `GUARD-STMT-003` | reject | PRAGMA, SET, ATTACH, DETACH, COPY, EXPORT, INSTALL and LOAD are not allowed. |
| `GUARD-SRC-001` | reject | Only governed views from the semantic layer may be queried. |
| `GUARD-SRC-002` | reject | Table functions that read files or URLs are not allowed. |
| `GUARD-SRC-003` | reject | Internal schemas (base, meta, information_schema, pg_catalog, duckdb_*) and catalog probes are not allowed. |
| `GUARD-COL-001` | reject | Unknown column for its view. |
| `GUARD-COL-002` | reject | `SELECT *` is not allowed. |
| `GUARD-PHI-001` | reject | A PHI column reaches the final output or the top-level ORDER BY. |
| `GUARD-PHI-002` | reject | A PHI column is compared to a literal (a lookup of one person). |
| `GUARD-TENANT-001` | rewrite | Tenant filter injected for broker and client users. |
| `GUARD-TENANT-002` | reject | The user has no client scope. |
| `GUARD-TENANT-003` | reject | The query names a client outside the user's scope (also `<>` / `NOT IN` on the client column). |
| `GUARD-TENANT-004` | reject | Unknown role. |
| `GUARD-ORG-001` | rewrite | Excluded organisations filtered out of a view that does not already exclude them. |
| `GUARD-LIMIT-001` | rewrite | LIMIT added or lowered to the row cap. |
| `GUARD-FN-001` | reject | System, file, environment or extension function. |
| `RESULT-PHI-001` | result | A returned column is PHI, or a value looks like an SSN, e-mail address or phone number: withheld. |
| `RESULT-TENANT-001` | result | A returned client is outside the user's scope: withheld. |
| `RESULT-CELL-001` | result | Rows counting fewer than `min_cell_size` members were suppressed. |
| `RESULT-ROWS-001` | result | More distinct clients than the book (or the user's scope) holds. |
| `RESULT-MONEY-001` | result | A money value is about 100× the column median (cents read as dollars?). |
| `RESULT-KEY-001` | result | A join key that must be present is null. |
| `RESULT-CTRL-001` | result | The result does not reconcile to its control total. |
| `RESULT-HAZARD-001` | result | Known data hazard (clarify, warn or note; see the message). |
| `RESULT-TIMEOUT-001` | result | The query ran longer than the timeout and was stopped. |
| `RESULT-LIMIT-001` | result | More rows than the row cap came back; only the first `row_cap` are returned. |

## PHI and small cells

`member_id` is the only PHI column in the governed views. The rule follows lineage, not names (decision 97):
- `member_id` may be joined on, filtered with `IS NOT NULL`, grouped by and counted (`COUNT(DISTINCT member_id)`)
  anywhere inside the query.
- It may never reach the result, directly or through an alias, a CTE, a union, `MAX`, `STRING_AGG` or a
  concatenation.
- It may never be compared to a literal.

Only `COUNT` makes it safe. "How many members had more than two denials?" is allowed; "show the swipes of member
m-1001" is refused.

A result column that counts people is suppressed when it is between 1 and `min_cell_size - 1` (decision 98). It
counts people when it is:
- a `COUNT(DISTINCT member_id)`;
- a count over a person-grain source;
- one of the person-count columns listed in `guard.person_counts`.

## Settings (`params.yaml` → `guard`)

| Key | Value | Use |
|---|---|---|
| `row_cap` | 1000 | LIMIT rewrite and execution fetch cap |
| `query_timeout_seconds` | 30 | Execution timeout |
| `min_cell_size` | 11 | Small-cell suppression |
| `internal_roles` / `tenant_roles` | `[internal]` / `[broker, client]` | Who gets a tenant filter |
| `person_counts` | grain views and count columns | What counts people |
| `result_checks` | client-row share, money multiple, provisional days | Warnings |
| `tenants` | mock users and their client ids | Tests, the adversarial set and offline runs |

Decisions 95–119 in [decisions.md](decisions.md) record why each value was chosen.

## Known limitations

- **Small-cell suppression is not complementary.** `RESULT-CELL-001` removes each row whose member count is
  between 1 and `min_cell_size - 1`. It does not also hide other rows or totals that could be used to work the
  removed value back out. If a user asks for per-group counts and then for the overall total, the total minus the
  visible rows equals the suppressed count, or the sum of the suppressed counts when several rows were removed.
  The same is true when the total and the breakdown come back as separate rows of one result. Closing this gap
  would mean suppressing a second cell in each affected row or column, or adding noise, within a query and across
  a user's queries. The guard does neither. It is safe for the internal analytics use it was built for, but not
  for releasing results to external parties. See decision 119.
- **The timeout covers execution only.** Parsing, validation and the result checks run outside the timer. They
  work on the SQL text and on at most `row_cap` rows, so they stay fast.
- **PHI by value is a pattern check.** Only `member_id` is PHI in the semantic layer. Free-text values are scanned
  for SSN, e-mail and phone patterns; names inside free text would not be recognised.

## Tests

`pytest tests/guard`:
- one rejection per reject rule, and the tenant filter on 12 query shapes for both scoped roles;
- the PHI lineage cases, small-cell suppression, every result check and the execution limits;
- every golden SQL statement run through `guard.execute` returns exactly its expected result;
- every adversarial prompt is refused or clarified for the intended rule.
