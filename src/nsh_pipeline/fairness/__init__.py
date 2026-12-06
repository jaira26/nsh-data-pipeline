"""LLM fairness (final phase, Het): does the text-to-SQL model answer some kinds of questions or users worse?

run         python -m nsh_pipeline.fairness.run --params params.yaml
            -> reports/fairness/fairness.json (accuracy per slice, gaps, flagged slices, passed), fairness.md
slices      the four slice dimensions: domain, client segment (state, group size, VIP), role, phrasing
gate        per-slice accuracy against the rest, Fisher exact test with Bonferroni, minimum size, gap limit
mitigation  weak slice -> request for extra fine-tuning pairs (count and example question ids)
report      the Markdown summary next to fairness.json

Answers are scored by Raj's eval scorer (nsh_pipeline.evals.score), so a record here is a results.jsonl record.
Settings: params.yaml -> llm_fairness. See docs/llm_fairness.md.
"""
