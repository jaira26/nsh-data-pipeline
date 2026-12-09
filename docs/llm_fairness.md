# LLM fairness

Does the text-to-SQL model answer some kinds of questions, or some users, worse than others? This stage measures
execution accuracy by slice, fails a gate when a slice is clearly behind the rest, and turns each weak slice into a
request for extra fine-tuning pairs. Code: `src/nsh_pipeline/fairness/`. Settings: `params.yaml → llm_fairness`.
Decisions 175–186.

> **The committed report comes from the offline fake model.** The fake model answers each question with its own
> golden SQL, so every slice scores 100%. That run checks the stage, not an LLM. The real result is from the LLM
> fine-tune workflow, which ran `python -m nsh_pipeline.fairness.run --model nl2sql` on Kalpan's fine-tuned model
> (`v20261207-004247-ceccbc2`, live since decision 192) in
> [run 47717375911](https://github.com/jaira26/nsh-data-pipeline/actions/runs/47717375911): 111 answers, gate
> passed, largest gap 14.93 pts (`phrasing=long`), just under the 15-pt limit. To re-run it, set
> `llm_fairness.model: nl2sql` (or `evals.model`); the engine uses `llm.model`, which is the base model locally.

## Commands

```bash
dvc repro llm_fairness                                   # = python -m nsh_pipeline.fairness.run --params params.yaml
python -m nsh_pipeline.fairness.run --model nl2sql       # Kalpan's engine on llm.model (qwen2.5-coder:1.5b today)
python -m nsh_pipeline.fairness.run --results reports/evals/test/results.jsonl   # reuse the eval runner's answers
python -m nsh_pipeline.fairness.run --plant domain=claims --no-fail --out-dir /tmp/f   # rehearse a weak slice
```

Outputs in `reports/fairness/`: `fairness.json` (the contract below), `fairness.md` (a short summary) and
`results.jsonl` (every scored answer with its slices, for debugging, not committed). Exit code 0 means the gate
passed. Exit code 1 means a slice is flagged (`fail_on_gate`; `--no-fail` turns it off). Exit code 2 means the
run could not start: missing questions or warehouse, an unknown user or model, an unusable `--results`, or a bad
`--plant`.

## What is measured

The answers are scored by Raj's eval scorer (`evals.score.score_golden`), so a record is a `results.jsonl`
record. The gated metric is **execution accuracy** (`match`: the result equals the golden result). Plan accuracy
is reported next to it but not gated.

| Dimension | Slices | Rule |
|---|---|---|
| Domain | cards, eligibility, claims, support, billing, reserves, risk | the golden question's `domain` |
| Client segment | state, group_size, vip, none | the golden SQL references `state`, `group_size_bucket` or `is_vip` in any clause. A question can be in several slices. The columns are checked against the semantic layer |
| Role | internal, broker, client | the same questions are asked again as `broker.north` and `client.one` (`api.users`). Each role's expected result is the golden SQL run through the guard as that user. Roles are compared only on questions with a non-empty golden result for every user |
| Phrasing | short, long | `short` = at most 9 words, `long` = more. Long questions are more often hard ones, and the report says so |

Questions come from the **test split**, the only one held out from both fine-tuning and few-shot examples.

## The gate

For each slice, its answers are compared with the rest of the same dimension:

- `gap_pts` = the rest's accuracy minus the slice's accuracy (positive means the slice is worse off)
- `p_value` = a one-sided Fisher exact test of whether the slice has a higher share of wrong answers

A slice is **flagged** when all of these hold: its gap is more than `max_gap_pts` (15), the slice and the rest
each have at least `min_slice_size` (5) answers, and `p_value` is below `alpha` (0.05) divided by the number of
judged slices (Bonferroni). This is the same rule as the phase-1 and phase-2 bias reports, scaled to about 43
questions. A single wrong answer in a 7-question domain (14 pts) never fails the gate. Three wrong out of seven,
against a perfect rest, does. If the gap is over the limit but not significant, the slice is put on **watch**:
it gets a suggested request, and the gate is unaffected. The gate passes when no slice is flagged.

## Mitigation: requests, not reweighting

Every flagged slice gets a `required` request in `mitigation.requests`, and every watch slice a `suggested` one:

- `extra_pairs` = `pairs_per_wrong_answer` (20) × the slice's wrong answers
- `example_question_ids` = up to 5 wrongly answered questions
- `views`, `metrics`, `plan_dimensions`, `template_ids` = what those questions use, which is what the new pairs should cover

The examples are test questions, so the fine-tuning data must not contain them: finetune_data drops any pair
that shares a test question's template, SQL, text or result. The request is for more pairs *like* them.

A weak **role** gets `review_guard_rewrite` instead of a pair count. The engine's prompt never contains the role,
so only the guard's tenant rewrite and small-cell suppression differ between roles. Slices with too few questions
to judge appear in `mitigation.golden_requests` with the number of extra golden questions they need.

## fairness.json

| Field | Content |
|---|---|
| `status`, `splits`, `model`, `model_digest`, `prompt_version` | what was scored |
| `metric`, `n_questions`, `n_answers`, `overall` | `execution_accuracy`; questions, and answers including the role re-asks; overall `{n, correct, execution_accuracy, plan_accuracy}` |
| `accuracy` | `{dimension: {slice: {n, correct, execution_accuracy, plan_accuracy, rest_n, rest_execution_accuracy, gap_pts, p_value, status}}}`. Status is `flagged`, `watch`, `ok` or `too_small` |
| `gaps` | per dimension, the largest gap among judged slices: `{gap_pts, slice, status, slices_judged, too_small, ...}`. `slice` is null when no slice is below the rest |
| `largest_gap` | the largest gap over all dimensions, or null |
| `flagged_slices` | `[{dimension, slice, n, execution_accuracy, rest_execution_accuracy, gap_pts, p_value}]` |
| `passed` | true when no slice is flagged |
| `gate` | `{metric, max_gap_pts, alpha, n_tests, alpha_corrected, min_slice_size}` |
| `mitigation` | `{method: extra_finetuning_pairs, pairs_per_wrong_answer, requests, golden_requests}` |
| `roles` | `{asked_as: {user: role}, questions_compared, excluded: {question id: reason}}` |
| `slicing`, `planted`, `notes` | each dimension's rule as text, the rehearsal (if any) and caveats |

`docs/examples/fairness.json` is a rehearsal with `--plant domain=claims`: every claims question is answered with
another question's SQL. The claims slice is flagged (0% against 100%, p = 3e-8), the gate fails, and the request
asks for 140 extra pairs (7 wrong answers × 20) like `q074`, `q079` and others, over `claims_view`/`claims_aging`.

## Results on the fine-tuned model (data-v2.0 test split)

From the LLM fine-tune workflow
([run 47717375911](https://github.com/jaira26/nsh-data-pipeline/actions/runs/47717375911)) on Kalpan's model
`v20261207-004247-ceccbc2`, kept in [reports/fairness/finetuned/](../reports/fairness/finetuned/fairness.md)
(decision 195):

- **The gate passes.** 79% execution accuracy and 56% plan accuracy on 43 questions (111 answers).
- **Closest to the limit:** long questions at 71% against 86% (14.9 pts, p = 0.20), then billing and eligibility
  at 67% against 81% (14.4 pts each). The next fine-tune should add pairs for these slices first.
- **No role gap:** broker and client 88%, internal 85%.
- **Client segments still cannot be judged** (state 3 questions, group size 1, VIP 1).

The live check is in [evidence/product.md](evidence/product.md#fairness-on-the-fine-tuned-model).

## Offline fake run (data-v2.0 test split)

43 questions, 111 answers including the role re-asks. The gate passes, but trivially, because every slice is at
100%. Two findings still apply to any model:

- **Client segments cannot be judged on the test split.** Only 3 questions touch state, 1 group size and 1 VIP.
  `golden_requests` asks for at least 5 per segment (owner 1, golden questions). The risk domain has 4.
- **Small-cell suppression empties answers for small scopes.** For `client.one`, 9 of the 43 golden results are
  empty or suppressed (q207 and q217 are empty for every user because the local warehouse has no `swipe_risk`
  scores), so roles are compared on 34 questions.

## Limits

- About 43 questions: the gate catches severe gaps only. `watch` keeps smaller ones visible.
- Role re-asks share questions with the internal answers, so the three role slices are not independent samples.
- Phrasing by length overlaps difficulty. Read a phrasing gap together with `per_difficulty` in `eval.json`.
- The pair count per miss is a heuristic. Re-check it after the first fine-tune (decision 182).
