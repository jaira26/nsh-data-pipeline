# Fine-tuning dataset (question → SQL)

Owner: Jairaghavendra. Consumer: `nsh_pipeline.finetune.train` (Kalpan).

```powershell
dvc repro finetune_data          # python -m nsh_pipeline.semantic.finetune_data --params params.yaml
```

Output (DVC, never Git): `data/finetune/train.jsonl`, `data/finetune/validation.jsonl`, `data/finetune/summary.json`.

```json
{"id": "ft-0022ed75acfd", "question": "What is the number of COBRA enrollments for coverage tier EC?",
 "schema_context_views": ["member_benefits_view"],
 "sql": "SELECT COUNT(*) FILTER (WHERE is_cobra) AS cobra_enrollment_count FROM member_benefits_view WHERE coverage_tier = 'EC'",
 "template_id": "filtered|member_benefits_view|cobra_enrollment_count|coverage_tier=EC"}
```

`schema_context_views` are the views to put in the prompt (`layer.schema_context(views)`), so training and
inference prompts are built the same way.

## How pairs are made

Templates over the semantic layer, each with 2–3 paraphrases:

| Kind | Example question | SQL shape |
|---|---|---|
| `overall` | What is the swipe denial rate? | one aggregate |
| `by_dim` | Break down the total amount denied by service category. | `GROUP BY` a dimension |
| `top_n` | Which 3 state groups have the highest total revenue billed? | `ORDER BY ... DESC LIMIT n` |
| `filtered` | What is the number of claims for priority High? | `WHERE` an enum value |
| `by_month` | How did the number of tickets change month by month? | `GROUP BY` month |
| `in_month` | What was the total amount paid in March 2025? | one calendar month |
| `by_client_dim` | What is the number of tickets by client state? | join `clients_view` |

Every SQL is executed on the read-only warehouse; pairs that fail or return no rows are dropped. If there are
more than `max_pairs` (5,000), templates are sampled with the seed.

## No leakage into the test set

A pair is dropped when it shares any of these with a **test** question in `evals/questions.jsonl`:
the `template_id`, the normalised SQL, the question text, or the same views with the same result. Paraphrases
of one template always go to the same split (train / validation, 90/10 by a hash of the template id), so
validation measures new questions, not new wordings.

## Current size (198 golden questions, 39 of them test)

| Data | Pairs | Train | Validation | Templates | Dropped for test leakage |
|---|---|---|---|---|---|
| small `data-v1.1` (6 months) | 2,922 | 2,643 | 279 | 1,356 | 29 |
| small `data-v2.0` (36 months) | 5,000 (cap) | 4,514 | 486 | 2,408 | 22 |

On v1.1 the set is just under the 3,000 target because the 39 test questions block their templates; with the
36-month history (`data-v2.0`) the month templates grow and the set reaches the 5,000 cap.

Tests (`tests/semantic/test_finetune_data.py`): records follow the interface; every SQL runs and returns rows;
no test template, SQL or question text appears; templates never straddle splits; ids unique; no PHI column in
any SQL; same seed → byte-identical output; `max_pairs` respected; every view has templates.
