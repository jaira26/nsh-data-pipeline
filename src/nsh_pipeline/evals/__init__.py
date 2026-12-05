"""Evaluation harness and CI gate for the NL2SQL engine (final phase, Raj).

run       python -m nsh_pipeline.evals.run --split validation|test|adversarial --model ...
          -> reports/evals/<split>/eval.json (fields in schema.EVAL_FIELDS); non-zero exit when the gate fails
schema    the eval.json contract (published day 1; example in docs/examples/eval.json)

The question files live at the repo root: evals/questions.jsonl (golden, Jairaghavendra) and
evals/adversarial.jsonl (adversarial, Raj).
"""
