# LLM fine-tuning (`nsh_pipeline.finetune`)

Final phase, Kalpan. LoRA fine-tuning of an open-source SQL model (Qwen2.5-Coder-1.5B-Instruct; 0.5B for quick
runs) on the question → SQL pairs, on a Vertex AI Spot T4, tracked in MLflow, exported to a GGUF model that Ollama
serves, and chosen against the untuned model on validation execution accuracy.

## Result (run `ft-20261206-165948`)

| | Untuned Qwen2.5-Coder-1.5B | Fine-tuned (`nsh-sql`) |
|---|---|---|
| Execution accuracy, 40 validation questions (engine + guard) | 50% | **67.5%** |
| Valid SQL | 80% | 85% |
| Easy / medium / hard | 69% / 50% / 31% | 77% / 79% / 46% |
| p95 latency (laptop CPU) | 3.4 s | 3.4 s |

Training: 1,500 examples, 1 epoch, 93 steps of 16, ~22 min on one Spot T4 (fp16); eval loss 0.051; MLflow
experiment `nsh-llm-finetune`, run `0ff2111a`. Evidence: `reports/finetune/selection.json` (untuned) and
`reports/finetune/finetuned/selection.json`. The four files are in `gs://nsh-capstone-hiral-vertex/uploads/
ft-20261206-165948/`, where `finetune.yml` (source=upload) registers them.

## Pipeline

| Step | Command | Output |
|---|---|---|
| Chat examples | `python -m nsh_pipeline.finetune.dataset` (DVC stage `finetune_examples`) | `data/finetune_sft/{train,validation}.jsonl`, `summary.json` |
| Check (any machine) | `python -m nsh_pipeline.finetune.train --dry-run` | data and settings checked, MLflow run |
| Train on Vertex AI | `GCP_PROJECT_ID=nsh-capstone-hiral python -m nsh_pipeline.finetune.vertex` (`--print` shows the job, `--quick` = 0.5B smoke run) | `gs://<bucket>/runs/<run id>/out/`: `adapter/`, `merged/`, `run.json` |
| Collect | `python -m nsh_pipeline.finetune.vertex --collect <run id>` | `models/llm/<run id>/` + MLflow run |
| Train here (GPU) | `python -m nsh_pipeline.finetune.train [--quick]` | `models/llm/<run>/` |
| Tune | `python -m nsh_pipeline.finetune.tune [--limit 60]` | `reports/finetune/tuning.json` |
| Export | `LLAMA_CPP_DIR=<llama.cpp> LLAMA_CPP_PYTHON=<venv>/bin/python python -m nsh_pipeline.finetune.export --run-dir models/llm/<run>` | `model.gguf` (Q8_0), `Modelfile`, `model_card.md` |
| Hand over | `gcloud storage cp models/llm/<run>/{model.gguf,Modelfile,model_card.md,run.json} gs://nsh-capstone-hiral-vertex/uploads/<run>/` | registered and deployed by `finetune.yml` |
| Select | `python -m nsh_pipeline.finetune.select [--production nsh-sql-ft:vN]` | `reports/finetune/selection.json` |
| Retrain (loop) | `python -m nsh_pipeline.finetune.retrain --through YYYY-MM [--local]` | `reports/finetune/retrain.json` |

The GPU libraries are in `requirements-finetune.txt` (the Vertex AI job installs them); nothing else needs them.
They are **pinned** to versions that work with PyTorch 2.4 in Vertex AI's `pytorch-gpu.2-4` image: newer
`transformers` releases need PyTorch ≥ 2.6 and switch themselves off on 2.4.

### On a T4 (what the first run taught)
| Issue | Setting / fix |
|---|---|
| bf16 is only emulated on a T4 (compute capability 7.5), and very slow | fp16 unless the GPU is 8.0+ (L4, A100) |
| 4-bit QLoRA dequantizes constantly: ~3× slower on a T4 | `finetune.quantize: none` (plain LoRA; 1.5B in fp16 is 3 GB) |
| Batch 4 × ~1,000 tokens × Qwen's 152k vocabulary runs out of memory | `batch_size: 1`, `grad_accum: 16` (same effective batch) |
| The Qwen2.5 chat template has no generation markers for an assistant-only loss | loss on the whole conversation |
| Spot machines can be stopped | checkpoints every 50 steps; the restarted job resumes |
| The job's `gs://` output folder written as a local path is lost | written through Vertex AI's `/gcs/` mount |
| Current Ollama cannot import Qwen2 safetensors ("unsupported MLX architecture") | GGUF via llama.cpp's converter (Q8_0) |
| gcloud's parallel downloads can hang under Python 3.14 | `CLOUDSDK_STORAGE_PROCESS_COUNT=1 CLOUDSDK_STORAGE_THREAD_COUNT=1` |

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
LoRA r=16 / alpha=32 on every attention and MLP projection of the 16-bit base (`quantize: none`; `4bit` gives
QLoRA for bigger models), cosine schedule, fp16 on one Spot NVIDIA T4 (bf16 on an L4), 1,500 of the 4,678 examples
(a seeded random sample with the same mix of SQL, refusal and clarify examples), 1 epoch. Search (`finetune.search`): rank 8–32,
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
the GGUF export, the Vertex AI job spec (Spot T4), code upload and collect, the retrain plan and its outcomes.
