# LLM fine-tuning (`nsh_pipeline.finetune`)

Final phase, Kalpan. QLoRA fine-tuning of an open-source SQL model, **Qwen2.5-Coder-1.5B-Instruct** (0.5B for
smoke runs), on the question → SQL pairs, tracked in MLflow, exported to a quantized model that Ollama serves,
and chosen against untuned baselines on validation execution accuracy. 1.5B because it fine-tunes on one T4 in
about an hour and serves on a CPU Cloud Run instance in a few seconds per answer, so nothing in serving needs a GPU.

## Where it runs

| What | Project | Why |
|---|---|---|
| Fine-tuning job (GPU) | **`mlops-514419`** (course project): Vertex AI, one **Spot NVIDIA T4**, `us-central1` | It has Vertex AI Spot T4 training quota; the L4 request for `nsh-capstone-hiral` was denied |
| Registry, Cloud Run (`arp-api`, `arp-llm`), CI, alerts | **`nsh-capstone-hiral`** (Hiral) | Unchanged; the fine-tuned model is published into its `nsh-models` registry |

Settings: `params.yaml → finetune.vertex` (project, bucket, machine, Spot) and `finetune.publish` (target registry).

## Run it

| Step | Command | Output |
|---|---|---|
| 1 Chat examples | `python -m nsh_pipeline.finetune.dataset` (DVC stage `finetune_examples`) | `data/finetune_sft/` |
| 2 Check | `python -m nsh_pipeline.finetune.train --dry-run` | data and settings checked |
| 3 Submit | `python -m nsh_pipeline.finetune.vertex` (`--print` shows the job; `--quick` = 0.5B smoke run) | job in `mlops-514419`; prints the run id |
| 4 Collect | `python -m nsh_pipeline.finetune.vertex --collect <run id>` | `models/llm/<run id>/` (adapter, merged, run.json) + MLflow run |
| 5 Export | `python -m nsh_pipeline.finetune.export --run-dir models/llm/<run id>` (Ollama running) | `model.gguf` (Q4_K_M, ~1 GB), `Modelfile`, `model_card.md`; model `nsh-sql` in local Ollama |
| 6 Select | `python -m nsh_pipeline.finetune.select --limit 60` | `reports/finetune/selection.json` + MLflow |
| 7 Publish | `python -m nsh_pipeline.finetune.publish --run-dir models/llm/<run id>` | version `<run id>` of `nsh-sql` in `nsh-models` |
| 8 Serve | `GCP_PROJECT_ID=nsh-capstone-hiral MODEL_VERSION=<run id> bash deploy/deploy_llm.sh` | Cloud Run `arp-llm` + `arp-api` switched to the engine |

Tuning (`finetune.tune`) and `finetune.retrain --local` run on any machine with a GPU; the GPU libraries are in
`requirements-finetune.txt` (the Vertex AI job installs them).

### The Vertex AI job
`finetune.vertex` uploads `code.tgz` (src/, params.yaml, requirements-finetune.txt) and the chat examples to
`gs://mlops-514419-nsh-finetune/runs/<run id>/`, so the job needs neither a git push nor DVC credentials. It runs
Vertex AI's PyTorch GPU training image on `n1-standard-8` + 1 T4 (Spot), installs the fine-tuning libraries and
runs `finetune.train --merge`, writing through the `/gcs/` mount. **fp16** on the T4 (no bf16 support; bf16 is used
automatically on an L4). Checkpoints every `train.save_steps`; if Google stops the Spot machine, Vertex AI restarts
the job and training resumes from the last checkpoint. MLflow stays on the laptop: `--collect` logs the run.

One-time setup in `mlops-514419` (Vertex AI API enabled; the job runs as the project's default compute identity):
```bash
gcloud storage buckets create gs://mlops-514419-nsh-finetune --project mlops-514419 --location us-central1 --uniform-bucket-level-access
```

### Serving: `arp-llm` on Cloud Run (`deploy/deploy_llm.sh`, `Dockerfile.llm`)
Ollama with the model inside the image (one image = one model version, like `arp-api`), private
(`--no-allow-unauthenticated`), 4 vCPU / 8 GiB, no GPU (`params.yaml → deploy.llm`). `arp-api`'s service account
may call it; the engine adds a Google identity token to each call (`LLM_AUTH=gcp_id_token`). The script then sets
`API_ENGINE=nl2sql`, `LLM_BASE_URL`, `LLM_MODEL=nsh-sql` on `arp-api` (these survive `deploy/deploy.sh` runs).
Without `MODEL_VERSION` it serves the untuned base model, to test the stack before fine-tuning. Locally the same
pair runs with `docker-compose.llm.yaml` (`LLM_MODEL_DIR=models/llm/<run id>`).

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
loss on the assistant replies only (trl), fp16 on one NVIDIA T4 (bf16 on an L4). Search (`finetune.search`): rank 8–32,
learning rate 1e-4–2e-4, 2–3 epochs; objective = validation execution accuracy through the real engine.
Warm start for retraining: `--init-adapter <production adapter>`.

## Selection
Every candidate is scored through Raj's guard, exactly as it would run in production. Every candidate
(`finetune.selection.candidates`: untuned Qwen2.5-Coder 1.5B, untuned 7B as the larger reference, and the
fine-tuned 1.5B `nsh-sql`) answers the validation questions through the same engine. Result = execution accuracy
(golden tolerance; column names/order ignored, row order only when it matters), valid-SQL rate, p50/p95
latency, accuracy by domain and difficulty. The most accurate model within the p95 latency budget wins; with
`--production`, it is promoted only if it beats production by `min_improvement`.

## Tests
`tests/finetune/` (offline: fake trainer, fake LLM answering with golden SQL): settings, examples and leak
removal, guard on training SQL, result matching, accuracy, dry run, tracked run, tuning, selection rules,
export plan, the Vertex AI job spec, the retrain plan and its outcomes.
