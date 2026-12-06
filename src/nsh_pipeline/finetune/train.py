"""QLoRA fine-tuning of the open-source SQL model on the chat examples (finetune.dataset).

    python -m nsh_pipeline.finetune.train --params params.yaml --dry-run          # any machine: checks only
    python -m nsh_pipeline.finetune.train --params params.yaml --quick            # small model, short run
    python -m nsh_pipeline.finetune.train --params params.yaml --merge            # 1.5B on one T4 (Vertex AI)
    python -m nsh_pipeline.finetune.train --params params.yaml --init-adapter models/llm/prod/adapter  # warm start

Method: 4-bit NF4 base model (bitsandbytes), LoRA adapters on every attention and MLP projection (peft),
supervised fine-tuning on the assistant replies only (trl). The prompt format is the engine's (same code).
Precision follows the GPU: bf16 on L4/A100, fp16 on T4 (no bf16 support). Checkpoints are saved every
train.save_steps and a restarted job resumes from the last one (Vertex AI Spot machines can be stopped).
Every run is an MLflow run: parameters, train/eval loss, data hashes, prompt version, git SHA, adapter.
The heavy libraries are imported only for a real run (requirements-finetune.txt); --dry-run needs none.

Output (output_dir, default models/llm/<run name>; gs:// paths are written through Vertex AI's /gcs/ mount):
    adapter/            LoRA adapter + tokenizer
    merged/             --merge: the adapter merged into the base model (16-bit), ready for export
    checkpoints/        resumable training state
    run.json            settings, data summary, metrics, MLflow run id
"""
from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import time
from pathlib import Path

from nsh_pipeline.config import load_params
from nsh_pipeline.finetune.settings import finetune_settings
from nsh_pipeline.nl2sql.prompt import PROMPT_VERSION

logger = logging.getLogger(__name__)
ROLES = {"system", "user", "assistant"}


def read_examples(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `python -m nsh_pipeline.finetune.dataset` first")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def check_examples(examples: list[dict], max_seq_len: int) -> dict:
    """Format checks every run does before touching a GPU; returns size statistics."""
    if not examples:
        raise ValueError("no training examples")
    lengths = []
    for i, ex in enumerate(examples):
        messages = ex.get("messages") or []
        roles = [m.get("role") for m in messages]
        if not messages or roles[0] != "system" or roles[-1] != "assistant" or not set(roles) <= ROLES:
            raise ValueError(f"example {i}: messages must start with system and end with assistant, got {roles}")
        json.loads(messages[-1]["content"])      # the target is the engine's JSON reply
        lengths.append(sum(len(m["content"]) for m in messages) // 4)   # ~4 characters per token
    lengths.sort()
    too_long = sum(n > max_seq_len for n in lengths)
    return {"examples": len(examples), "approx_tokens_p50": lengths[len(lengths) // 2],
            "approx_tokens_max": lengths[-1], "over_max_seq_len": too_long}


def local_path(path) -> Path:
    """gs://bucket/x -> /gcs/bucket/x (Vertex AI mounts Cloud Storage there); other paths unchanged."""
    text = str(path)
    return Path("/gcs/" + text[len("gs://"):]) if text.startswith("gs://") else Path(text)


def choose_precision(cuda: bool, bf16_supported: bool) -> str:
    """bf16 where the GPU supports it (L4, A100), fp16 on older GPUs (T4), fp32 on CPU."""
    if not cuda:
        return "fp32"
    return "bf16" if bf16_supported else "fp16"


def _filtered(cls, **kwargs):
    """Only the keyword arguments this library version accepts (trl renames arguments between releases)."""
    accepted = set(inspect.signature(cls.__init__).parameters)
    return cls(**{k: v for k, v in kwargs.items() if k in accepted})


def run_training(settings: dict, train_examples: list[dict], val_examples: list[dict], output_dir: Path,
                 base_model: str, init_adapter=None) -> dict:  # pragma: no cover (needs a GPU and the ML stack)
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from transformers.trainer_utils import get_last_checkpoint
    from trl import SFTConfig, SFTTrainer

    lora, train = settings["lora"], settings["train"]
    # bf16 needs compute capability 8.0+ (A100, L4); a T4 (7.5) "supports" it only by slow emulation -> fp16
    precision = choose_precision(torch.cuda.is_available(),
                                 torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    if settings.get("quantize", "4bit") == "4bit":   # QLoRA: big models on a small GPU
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=dtype)
        model = AutoModelForCausalLM.from_pretrained(base_model, quantization_config=quant, device_map="auto",
                                                     torch_dtype=dtype)
        model = prepare_model_for_kbit_training(model)
    else:   # plain LoRA on 16-bit weights: a 1.5B model fits a T4 and trains several times faster than 4-bit
        model = AutoModelForCausalLM.from_pretrained(base_model, device_map="auto", torch_dtype=dtype)
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    if init_adapter:
        model = PeftModel.from_pretrained(model, str(init_adapter), is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                                                 target_modules=lora["target_modules"], task_type="CAUSAL_LM"))
    config = _filtered(
        SFTConfig, output_dir=str(output_dir / "checkpoints"), num_train_epochs=train["epochs"],
        max_steps=train["max_steps"], per_device_train_batch_size=train["batch_size"],
        per_device_eval_batch_size=train["batch_size"], gradient_accumulation_steps=train["grad_accum"],
        learning_rate=train["learning_rate"], warmup_ratio=train["warmup_ratio"], lr_scheduler_type="cosine",
        bf16=precision == "bf16", fp16=precision == "fp16", logging_steps=10, eval_strategy="steps",
        eval_steps=train["eval_steps"], save_strategy="steps", save_steps=train["save_steps"], save_total_limit=2,
        seed=settings["seed"], report_to=[], gradient_checkpointing=True, max_length=settings["max_seq_len"],
        # assistant_only_loss off: the Qwen2.5 chat template has no generation markers for an assistant mask
        max_seq_length=settings["max_seq_len"], assistant_only_loss=False, completion_only_loss=True)
    eval_examples = val_examples[: train.get("eval_examples") or len(val_examples)]   # periodic eval stays cheap
    trainer = _filtered(SFTTrainer, model=model, args=config, train_dataset=Dataset.from_list(train_examples),
                        eval_dataset=Dataset.from_list(eval_examples), processing_class=tokenizer, tokenizer=tokenizer)
    checkpoints = output_dir / "checkpoints"
    resume = get_last_checkpoint(str(checkpoints)) if checkpoints.exists() else None   # Spot restart
    result = trainer.train(resume_from_checkpoint=resume)
    metrics = {"train_loss": float(result.training_loss), "precision": precision, "resumed": bool(resume),
               **{k: float(v) for k, v in trainer.evaluate().items() if isinstance(v, (int, float))}}
    trainer.model.save_pretrained(output_dir / "adapter")
    tokenizer.save_pretrained(output_dir / "adapter")
    return metrics


def train(params: dict, *, output_dir=None, quick: bool = False, base_model: str | None = None, init_adapter=None,
          dry_run: bool = False, settings: dict | None = None, trainer=run_training, log_mlflow: bool = True,
          sft_dir=None, merge: bool = False, merger=None) -> dict:
    settings = settings or finetune_settings(params)
    base_model = base_model or (settings["quick_model"] if quick else settings["base_model"])
    sft = local_path(sft_dir or settings["sft_dir"])
    train_examples, val_examples = read_examples(sft / "train.jsonl"), read_examples(sft / "validation.jsonl")
    if quick:
        train_examples, val_examples = train_examples[:400], val_examples[:100]
    elif settings["train"].get("max_examples"):   # the examples are shuffled (fixed seed): a representative sample
        train_examples = train_examples[: int(settings["train"]["max_examples"])]
    data = {"train": check_examples(train_examples, settings["max_seq_len"]),
            "validation": check_examples(val_examples, settings["max_seq_len"])}
    run_name = f"{'dry-' if dry_run else ''}{base_model.split('/')[-1].lower()}-{time.strftime('%Y%m%d-%H%M%S')}"
    output_dir = local_path(output_dir or os.environ.get("AIP_MODEL_DIR") or Path(settings["output_dir"]) / run_name)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {"run_name": run_name, "base_model": base_model, "init_adapter": str(init_adapter or "") or None,
               "prompt_version": PROMPT_VERSION, "lora": settings["lora"], "train": settings["train"],
               "data": data, "dry_run": dry_run, "output_dir": str(output_dir)}
    started = time.perf_counter()
    summary["metrics"] = {} if dry_run else trainer(settings, train_examples, val_examples, output_dir, base_model,
                                                    init_adapter)
    if merge and not dry_run:
        if merger is None:  # pragma: no cover (needs the ML stack)
            from nsh_pipeline.finetune.export import merge_adapter as merger
        merger(base_model, output_dir / "adapter", output_dir / "merged")
        summary["merged"] = str(output_dir / "merged")
    summary["seconds"] = round(time.perf_counter() - started, 1)
    if log_mlflow:
        summary["mlflow_run_id"] = log_run(summary, settings, output_dir)
    (output_dir / "run.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    logger.info("%s %s: %s", "Checked" if dry_run else "Trained", run_name, summary["metrics"] or data)
    return summary


def log_run(summary: dict, settings: dict, output_dir: Path) -> str:
    import mlflow

    from nsh_pipeline.modeling.tracking import git_sha, setup_mlflow

    setup_mlflow(settings["mlflow"])
    with mlflow.start_run(run_name=summary["run_name"]) as run:
        mlflow.set_tags({"stage": "llm_finetune", "dry_run": str(summary["dry_run"]).lower(),
                         "prompt_version": summary["prompt_version"], "git_sha": git_sha(),
                         "base_model": summary["base_model"]})
        flat = {"base_model": summary["base_model"], "init_adapter": summary["init_adapter"] or "none",
                **{f"lora_{k}": v for k, v in summary["lora"].items() if k != "target_modules"},
                **{f"train_{k}": v for k, v in summary["train"].items()},
                **{f"{split}_examples": d["examples"] for split, d in summary["data"].items()}}
        mlflow.log_params(flat)
        numeric = {k: float(v) for k, v in (summary["metrics"] or {}).items()
                   if isinstance(v, (int, float)) and not isinstance(v, bool)}
        if numeric:
            mlflow.log_metrics(numeric)
        if (summary["metrics"] or {}).get("precision"):
            mlflow.set_tag("precision", summary["metrics"]["precision"])
        if (output_dir / "adapter").exists():  # pragma: no cover (real runs only)
            mlflow.log_artifacts(str(output_dir / "adapter"), artifact_path="adapter")
        return run.info.run_id


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning of the SQL model")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--base-model", default=None)
    parser.add_argument("--init-adapter", default=None, help="warm start from this adapter (production)")
    parser.add_argument("--quick", action="store_true", help="small model and a slice of the data")
    parser.add_argument("--dry-run", action="store_true", help="check data and settings; no model")
    parser.add_argument("--sft-dir", default=None, help="chat examples folder (default finetune.sft_dir; gs:// ok)")
    parser.add_argument("--merge", action="store_true", help="also save the adapter merged into the base model")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    summary = train(load_params(args.params), output_dir=args.output_dir, quick=args.quick,
                    base_model=args.base_model, init_adapter=args.init_adapter, dry_run=args.dry_run,
                    log_mlflow=not args.no_mlflow, sft_dir=args.sft_dir, merge=args.merge)
    print(json.dumps({k: summary[k] for k in ("run_name", "output_dir", "data", "metrics")}, indent=2))
    return summary


if __name__ == "__main__":
    main()
