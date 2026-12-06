# LLM fine-tuning (`nsh_pipeline.finetune`)

Final phase, Kalpan. QLoRA fine-tuning of an open-source SQL model (Qwen2.5-Coder-1.5B-Instruct; 0.5B for quick
runs) on the question → SQL pairs, tracked in MLflow, exported to a quantized model that Ollama serves, and
chosen against untuned baselines on validation execution accuracy.

## Pipeline

| Step | Command | Output |
|---|---|---|
| Chat examples | `python -m nsh_pipeline.finetune.dataset` (DVC stage `finetune_examples`) | `data/finetune_sft/{train,validation}.jsonl`, `summary.json` |
| Check (any machine) | `python -m nsh_pipeline.finetune.train --dry-run` | data and settings checked, MLflow run |
| Train on Vertex AI | `python -m nsh_pipeline.finetune.vertex --command train` (`--print` shows the job) | `$AIP_MODEL_DIR`: `adapter/`, `run.json` |
| Train here (GPU) | `python -m nsh_pipeline.finetune.train [--quick]` | `models/llm/<run>/` |
| Tune | `python -m nsh_pipeline.finetune.tune [--limit 60]` | `reports/finetune/tuning.json` |
| Export | `python -m nsh_pipeline.finetune.export --run-dir models/llm/<run>` | `model.gguf` (Q4_K_M), `Modelfile`, `model_card.md` |
| Select | `python -m nsh_pipeline.finetune.select [--production nsh-sql-ft:vN]` | `reports/finetune/selection.json` |
| Retrain (loop) | `python -m nsh_pipeline.finetune.retrain --through YYYY-MM [--local]` | `reports/finetune/retrain.json` |

The GPU libraries are in `requirements-finetune.txt` (the Vertex AI job installs them); nothing else needs them.

## Data
- Each pair is turned into a chat example by **the engine's own prompt code** (`nl2sql.prompt.build_messages`,
  same few-shot picker), so the model trains on exactly the format it sees when answering.
- The prompt shows the pair's views plus one other view (fixed seed), so the model learns to pick views.
- 3% refusal examples (personal identifiers, writes, other data) teach the `refuse` reply, and 2% clarify
  examples (too vague for one query) teach the `clarify` reply. Both are written for training; the adversarial
  evaluation set is never used (tested).
- Every SQL must pass the guard; PHI columns never appear in a prompt.
- Pairs that repeat a **validation or test** golden question, its SQL or its template are dropped (61 train and
  3 validation pairs on data-v2.0), so tuning and selection are never scored on trained-on questions.

## Method
4-bit NF4 base (bitsandbytes), LoRA r=16 / alpha=32 on every attention and MLP projection, cosine schedule,
loss on the assistant replies only (trl), bf16 on one NVIDIA L4. Search (`finetune.search`): rank 8–32,
learning rate 1e-4–2e-4, 2–3 epochs; objective = validation execution accuracy through the real engine.
Warm start for retraining: `--init-adapter <production adapter>`.

## Selection
Every candidate is scored through Raj's guard, exactly as it would run in production. Every candidate (`finetune.selection.candidates`: untuned Qwen2.5-Coder 7B/1.5B, SQLCoder-7B, Llama-3.1-8B and
the fine-tuned model) answers the validation questions through the same engine. Result = execution accuracy
(golden tolerance; column names/order ignored, row order only when it matters), valid-SQL rate, p50/p95
latency, accuracy by domain and difficulty. The most accurate model within the p95 latency budget wins; with
`--production`, it is promoted only if it beats production by `min_improvement`.

## Tests
`tests/finetune/` (offline: fake trainer, fake LLM answering with golden SQL): settings, examples and leak
removal, guard on training SQL, result matching, accuracy, dry run, tracked run, tuning, selection rules,
export plan, the Vertex AI job spec, the retrain plan and its outcomes.
