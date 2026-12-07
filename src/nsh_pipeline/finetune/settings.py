"""params.yaml -> finetune, with defaults. Every fine-tuning module reads its settings from here."""
from __future__ import annotations

import copy

DEFAULTS = {
    "base_model": "Qwen/Qwen2.5-Coder-1.5B-Instruct",   # small: fine-tunes on one T4, serves on a CPU
    "quick_model": "Qwen/Qwen2.5-Coder-0.5B-Instruct",   # smoke runs and fast trials
    "data_dir": "data/finetune",
    "sft_dir": "data/finetune_sft",   # not inside data/finetune: that is another DVC stage's output
    "output_dir": "models/llm",
    "reports_dir": "reports/finetune",
    "seed": 42,
    "distractor_views": 1,          # extra views in a training prompt, so the model learns to pick
    "refusal_share": 0.03,          # refusal examples added (PHI, writes, out of scope)
    "clarify_share": 0.02,          # clarify examples added (too vague for one query)
    "few_shot": 3,                  # same as nl2sql.few_shot: the training prompt equals the inference prompt
    "max_seq_len": 2048,
    "quantize": "4bit",             # 4bit = QLoRA (big models); none = plain LoRA on 16-bit weights (fast on a T4)
    "lora": {"r": 16, "alpha": 32, "dropout": 0.05,
             "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]},
    "train": {"learning_rate": 2e-4, "epochs": 2, "batch_size": 4, "grad_accum": 4, "warmup_ratio": 0.03,
              "eval_steps": 100, "save_steps": 100, "max_steps": -1,
              "eval_examples": None, "max_examples": None},   # caps for the periodic eval and the training set
    "search": [                      # tune: each trial overrides lora / train keys
        {"lora.r": 8, "lora.alpha": 16, "train.learning_rate": 2e-4},
        {"lora.r": 16, "lora.alpha": 32, "train.learning_rate": 2e-4},
        {"lora.r": 16, "lora.alpha": 32, "train.learning_rate": 1e-4, "train.epochs": 3},
        {"lora.r": 32, "lora.alpha": 64, "train.learning_rate": 1e-4},
    ],
    "eval_split": "validation",
    "eval_limit": None,              # cap questions per evaluation (fast trials); None = all
    "selection": {"latency_budget_ms": 8000, "min_improvement": 0.0, "candidates": [
        {"name": "qwen2.5-coder-1.5b-untuned", "backend": "ollama", "model": "qwen2.5-coder:1.5b"},
        {"name": "qwen2.5-coder-7b-untuned", "backend": "ollama", "model": "qwen2.5-coder:7b"},
        {"name": "nsh-sql (fine-tuned 1.5b)", "backend": "ollama", "model": "nsh-sql"},
    ]},
    # llama.cpp's convert_hf_to_gguf.py writes model.gguf at outtype; quantize_to (e.g. Q4_K_M) adds llama-quantize.
    # llama_cpp_dir / python: LLAMA_CPP_DIR / LLAMA_CPP_PYTHON override (finetune.export docstring).
    "export": {"outtype": "q8_0", "quantize_to": "", "llama_cpp_dir": "", "python": "", "ollama_name": "nsh-sql"},
    # The fine-tuning job runs in the project that has a GPU (Spot T4 quota), not necessarily the serving project.
    "vertex": {"project": "", "region": "us-central1", "machine_type": "n1-standard-8",
               "accelerator": "NVIDIA_TESLA_T4", "accelerator_count": 1, "spot": True,
               "image": "us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310:latest",
               "staging_bucket": "", "service_account": ""},
    "mlflow": {"experiment": "nsh-llm-finetune"},
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def finetune_settings(params: dict) -> dict:
    settings = _merge(DEFAULTS, params.get("finetune") or {})
    model_mlflow = (params.get("model") or {}).get("mlflow") or {}
    settings["mlflow"] = {"tracking_uri": model_mlflow.get("tracking_uri"), **settings["mlflow"]}
    return settings


def apply_trial(settings: dict, trial: dict) -> dict:
    """settings with dotted overrides applied, e.g. {"lora.r": 8, "train.learning_rate": 1e-4}."""
    out = copy.deepcopy(settings)
    for dotted, value in trial.items():
        *path, leaf = dotted.split(".")
        node = out
        for key in path:
            node = node[key]
        if leaf not in node:
            raise KeyError(f"unknown fine-tuning setting {dotted!r}")
        node[leaf] = value
    return out
