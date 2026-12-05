# Guardrails

Every SQL statement, whether a model wrote it or a saved report is re-running it, reaches the warehouse only through
`nsh_pipeline.guard.execute`. It runs these steps in order:

1. **Validate** (`guard.sql.validate`). The statement must be a single read-only SELECT over governed views and known
   columns. PHI may be used inside the query but must never reach the output or be compared to a literal. A client
   named in the query must be inside the user's scope. Every rejection carries a stable rule id (`guard/rules.py`).
2. **Rewrite.** For broker and client users, a tenant filter is added on every governed view the query uses. The
   query also gets a `LIMIT` of at most `guard.row_cap`.
3. **SQL hazards.** A domain trap, such as an "amount owed" computed from full-swipe fields, returns a clarification
   question and runs nothing.
4. **Run, with execution limits.** A timer stops any query that runs longer than `guard.query_timeout_seconds`; the
   answer is `failed` with `RESULT-TIMEOUT-001`. At most `row_cap + 1` rows are fetched, whatever the SQL says. Any
   rows past the cap are dropped and a `RESULT-LIMIT-001` warning is added. The LIMIT rewrite already caps rows, so
   this fetch cap is a second, independent check.
5. **Result checks.** If the result holds PHI or a client outside the user's scope, it is withheld. Rows that count
   fewer than `guard.min_cell_size` members are suppressed. Row-count, money-unit, null-key and control-total
   problems are returned as warnings next to the answer.

All thresholds live in `params.yaml` under `guard`. The decisions behind them are rows 95–119 in
[decisions.md](decisions.md).

## Known limitations

- **Small-cell suppression is not complementary.** `RESULT-CELL-001` removes each row whose member count is between 1
  and `min_cell_size - 1`. It does not also hide other rows or totals that could be used to work the removed value
  back out. If a user asks for per-group counts and then for the overall total, the total minus the visible rows
  equals the suppressed count, or the sum of the suppressed counts when several rows were removed. The same is true
  when the total and the breakdown come back as separate rows of one result. Closing this gap would mean suppressing
  a second cell in each affected row or column, or adding noise, within a query and across a user's queries. The
  guard does neither. It is safe for the internal analytics use it was built for, but not for releasing results to
  external parties. See decision 119.
- **The timeout covers execution only.** Parsing, validation and the result checks run outside the timer. They work
  on the SQL text and on at most `row_cap` rows, so they stay fast.
