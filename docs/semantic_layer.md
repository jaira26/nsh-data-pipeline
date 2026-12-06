# ARP data layer: warehouse, semantic layer, golden questions

Owner: Jairaghavendra (final phase, task assigner section 4.1). This is the data the LLM is allowed to see and
the questions it is graded on.

```
data/processed/*.parquet
   │  dvc repro build_warehouse      python -m nsh_pipeline.semantic.warehouse [--through YYYY-MM]
   ▼
data/warehouse/arp.duckdb            base.* (tables)   meta.build_info   main.* = 14 governed views
   │                                  ▲
   │  semantic_layer/*.yaml  ─────────┘ describes every governed view (tested: YAML ↔ database)
   │
   ├─ dvc repro golden               evals/golden_source.yaml → evals/questions.jsonl (split + expected result)
   └─ dvc repro finetune_data        → data/finetune/{train,validation}.jsonl (see docs/finetune_data.md)
```

Rebuild everything from scratch:

```powershell
dvc repro build_warehouse golden finetune_data
```

## Warehouse (`data/warehouse/arp.duckdb`)

- **Read-only for everyone but the build.** Open it with `nsh_pipeline.semantic.warehouse.connect()`, which uses
  `read_only=True`; any write raises. The build writes a temp file and swaps it in, so readers never see a half
  warehouse.
- **Only `main.*` views are queryable by the LLM** (`GOVERNED_VIEWS`). `base.*` and `meta.*` exist for the build
  and for tests; the validator rejects them.
- **Excluded organisations** (NS Demo, NSAI) are removed from every view.
- **Direct identifiers never enter the file**: member names, masked SSN, nswid, EIN, WEX id, employer code
  stay in `data/processed`. `member_id` (a pseudonymous key) is kept for joins and flagged `phi: true`.
- **Dates are `DATE`**, money is in **dollars** (`*_usd`).
- `--through YYYY-MM` builds the warehouse as it looked at the end of that month: later swipes, claims, tickets,
  bills, reserves and ledger rows are dropped, claims/tickets closed later count as open, and `claims_aging` is
  measured at the month end. Monitoring and retraining use this to rebuild "through the newest month".

### Governed views

| View | Grain | Domain |
|---|---|---|
| `clients_view` | client | eligibility |
| `members_view` | member (current version) | eligibility |
| `member_benefits_view` | member enrollment | eligibility |
| `swipes_view` | card swipe | cards |
| `substantiation_rate` | client × month | cards |
| `claims_view` | claim | claims |
| `claims_aging` | client × aging bucket (open claims) | claims |
| `tickets_view_qs` | ticket | support |
| `bills_view` | bill line (client × member × month) | billing |
| `book_of_business` | client × billing month | billing |
| `reserves_pricing` | client × month | reserves |
| `pmpm_monthly` | client × month | reserves |
| `ledger_view` | ledger transaction | reserves |
| `commissions_view` | client plan x month x AR/AP (+ adjustments) | billing |
| `swipe_risk` | scored swipe (denial model) | risk |

`book_of_business`, `pmpm_monthly`, `substantiation_rate` and `claims_aging` are the phase-1 feature tables
that were never merged, now built as governed views. `commissions_view` comes from the generator 2.0
`commissions` collection; with v1.x data its base table is created empty, so the views are the same for every
release.

`swipe_risk` is the denial model in the product: `scoring.run` (Kalpan) writes `data/scoring/swipe_risk.parquet`
and `swipe_risk.json`; the warehouse loads them into `base.swipe_risk` (threshold from the JSON) and the view
joins each score to its swipe: `client_id`, `service_date`/`service_month`, `service_category`, `amount_usd`,
`is_debit_card`, `needs_substantiation`, `actual_status`, `denial_probability`, `predicted_denied`, `threshold`,
`model_version`, `scored_at`. There is no member column: risk is never shown next to a member. Without the
Parquet (no production model yet, or CI on the sample) the table is empty, so the layer is the same either way;
`meta.build_info.scoring` records the model version, threshold and scoring time. `--through` cuts it with the
swipes. `build_warehouse` depends on `data/scoring` in `dvc.yaml`, so a re-score rebuilds the warehouse and the
golden answers.

## Semantic layer (`semantic_layer/*.yaml`)

One file per governed view; `semantic_layer/swipes_view.yaml` is the reference example.

```yaml
view: swipes_view
domain: cards
description: ...
grain: one row per swipe
tenant_column: client_id          # the validator injects the tenant filter on this column
time_column: service_date         # used for "in <month>" questions and --through
monthly_questions: true           # false when the date is not an activity date (hire_date, client_since)
columns:
  - {name: status, type: VARCHAR, description: ..., enum: [Approved, Denied, Partial, Pended],
     phi: false, dimension: true, label: swipe status}
joins:
  - {view: clients_view, condition: swipes_view.client_id = clients_view.client_id, relationship: many_to_one}
metrics:
  - {name: denial_rate, label: swipe denial rate,
     sql: "AVG(CASE WHEN status = 'Denied' THEN 1.0 ELSE 0.0 END)", unit: ratio, description: ...}
```

`semantic_layer/glossary.yaml` maps business words to views, columns, metrics or filters
(`"our clients" → clients_view.client_status = 'Active'`).

Python interface (`nsh_pipeline.semantic.layer`):

```python
layer = load_semantic_layer()
layer.views()                    # 14 view names
layer.columns("swipes_view")     # Column(name, type, description, phi, unit, enum, dimension, label)
layer.metrics()                  # Metric(name, view, sql, label, description, unit)
layer.glossary()                 # Term(term, definition, kind, maps_to, synonyms)
layer.phi_columns()              # {view: (column, ...)} for the validator
layer.schema_context(views)      # PHI-free schema text for the prompt
```

Today: 15 views, 71 metrics, 78 glossary terms.

Tests (`tests/semantic/test_layer.py`): every governed view has exactly one YAML; column names and types match
`DESCRIBE`; every metric runs; database values are inside each enum; tenant and time columns exist;
`member_id` is PHI everywhere; the prompt schema contains no PHI column; glossary targets exist.

## Golden questions (`evals/questions.jsonl`)

Hand-written in `evals/golden_source.yaml`; `dvc repro golden` runs each `golden_sql` on the warehouse and
writes one JSON line per question:

```json
{"id": "q002", "question": "What is the swipe denial rate for each service category?",
 "domain": "cards", "difficulty": "medium", "split": "dev",
 "golden_plan": {"views": ["swipes_view"], "metrics": ["denial_rate"], "dimensions": ["service_category"],
                 "filters": [], "time_range": null},
 "golden_sql": "SELECT service_category, AVG(...) AS denial_rate FROM swipes_view GROUP BY ...",
 "expected": {"columns": ["service_category", "denial_rate"], "rows": [["Dental", 0.169872], ...], "row_count": 4},
 "tolerance": {"abs": 0.0001, "rel": 0, "order_matters": false},
 "template_id": "by_dim|swipes_view|denial_rate|service_category"}
```

- **Domains**: cards, eligibility, claims, support, billing, reserves, risk. The 20 risk questions (q199-q218)
  read `swipe_risk`; 20 is a multiple of the 10-slot split pattern, so adding them moved no other question's
  split. Their expected answers depend on the production model and are regenerated when it is re-scored.
  q213 is conference demo report 6 (clients with the most high-risk swipes in June 2025).
  **Difficulty**: easy (one view, one aggregate), medium (group by / filter / time), hard (join, ranking, ratio).
- **Splits**: `dev` 60% (few-shot examples and engine development), `validation` 20% (model selection and
  tuning), `test` 20% (graded once). Stratified by domain × difficulty and deterministic.
- **Expected results are regenerated** whenever the data changes (`golden` depends on `data/warehouse`).
  Numbers are rounded to 6 decimals; dates are ISO strings.
- Read them with `nsh_pipeline.semantic.golden.load_questions(path, split="test")`.
- **Size: 198 questions**, 11 per domain × difficulty (66 easy / 66 medium / 66 hard) → about 119 dev,
  40 validation, 39 test. Easy and many medium questions reuse the fine-tuning template shapes (with their
  `template_id`); hard questions are hand-written joins, rankings, shares, window functions and CTEs.
  One of them is the **monthly MLR report** (member months, premium, claims paid, both PMPMs and MLR per month).
- Rules (tested): every stratum has dev, validation and test questions; no golden SQL uses a PHI column (the
  LLM never sees `member_id`); every `template_id` names a real template; all SQL runs on the v1.1 and v2.0
  warehouses with a non-empty result. Questions use 2025 dates so they work on both releases; client-type
  questions only become informative with `data-v2.0` (`client_type` is empty in v1.x).

Examples for day 1: `docs/examples/questions_sample.jsonl` (the 10 questions) and
`docs/examples/finetune_sample.jsonl` (20 fine-tuning pairs), both from the small `data-v1.1` release.
