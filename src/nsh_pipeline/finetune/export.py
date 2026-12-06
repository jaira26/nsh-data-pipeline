"""Fine-tuned model -> the GGUF file and Modelfile Ollama serves (what finetune.yml registers from uploads/).

    python -m nsh_pipeline.finetune.export --params params.yaml --run-dir models/llm/<run> [--dry-run]

Steps (each one checked; --dry-run prints the plan):
  1. merge   the LoRA adapter into the base model in 16-bit -> <run>/merged/ (skipped when the training job
             already merged it: `finetune.train --merge`, as the Vertex AI job does)
  2. gguf    llama.cpp's convert_hf_to_gguf.py -> <run>/model.gguf, written directly at export.outtype
             (q8_0: ~1.6 GB for 1.5B, near-lossless, no separate quantize build needed)
  3. quant   optional: llama-quantize to export.quantize_to (e.g. Q4_K_M, ~1 GB) when set
  4. files   Modelfile (FROM ./model.gguf, the Qwen2.5 ChatML template, temperature 0, fixed seed) and
             model_card.md (base, method, data, losses, MLflow run)
  5. ollama  `ollama create <name> -f Modelfile` when Ollama is installed (local testing)

Why llama.cpp and not `ollama create --quantize` from the merged model: current Ollama releases import
safetensors through an MLX path that does not support Qwen2 ("unsupported MLX architecture"), while a GGUF file
loads in every Ollama version (the serving image pins 0.12.6).

The converter needs a llama.cpp checkout (export.llama_cpp_dir or LLAMA_CPP_DIR) and a Python with its
requirements (export.python or LLAMA_CPP_PYTHON; default: this interpreter):
    git clone --depth 1 https://github.com/ggml-org/llama.cpp && python -m venv gguf-venv
    gguf-venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
    gguf-venv/bin/pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from nsh_pipeline.config import load_params
from nsh_pipeline.finetune.settings import finetune_settings
from nsh_pipeline.nl2sql.prompt import PROMPT_VERSION

# Qwen2.5 chat format (ChatML), as the model was trained: <|im_start|>role ... <|im_end|>
QWEN_TEMPLATE = '''TEMPLATE """{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{- range .Messages }}<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{ end }}<|im_start|>assistant
"""'''
PARAMETERS = """PARAMETER stop "<|im_end|>"
PARAMETER stop "<|im_start|>"
PARAMETER temperature 0
PARAMETER seed 42
PARAMETER num_ctx 4096
"""
MODELFILE = "FROM ./model.gguf\n" + QWEN_TEMPLATE + "\n" + PARAMETERS


def merge_adapter(base_model: str, adapter_dir: Path, out_dir: Path) -> None:  # pragma: no cover (ML stack)
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.float16, device_map="cpu")
    PeftModel.from_pretrained(model, str(adapter_dir)).merge_and_unload().save_pretrained(out_dir)
    AutoTokenizer.from_pretrained(str(adapter_dir)).save_pretrained(out_dir)


def model_card(run: dict, settings: dict, name: str) -> str:
    metrics = run.get("metrics") or {}
    data = run.get("data") or {}
    train_n = data.get("train", {}).get("examples")
    val_n = data.get("validation", {}).get("examples")
    method = "QLoRA: 4-bit NF4 base" if settings.get("quantize", "4bit") == "4bit" else "LoRA on the 16-bit base"
    export = settings["export"]
    quant = export.get("quantize_to") or export["outtype"]
    return f"""# {name}

Fine-tuned text-to-SQL model for the NSH Agentic Reporting Platform.

| | |
|---|---|
| Base model | `{run.get('base_model')}` (open source) |
| Method | {method}, LoRA r={run['lora']['r']}, alpha={run['lora']['alpha']} on attention + MLP; \
{metrics.get('precision', 'fp16')} |
| Training data | {train_n} chat examples (question → SQL over governed views, plus refusals and clarifications); \
validation {val_n} |
| Prompt version | `{PROMPT_VERSION}` (identical at training and inference) |
| Format | {quant.upper()} GGUF, Qwen2.5 chat template, served by Ollama (`{name}`) |
| Train / eval loss | {metrics.get('train_loss')} / {metrics.get('eval_loss')} |
| MLflow run | `{run.get('mlflow_run_id')}` |

**Intended use:** read-only SQL over the governed DuckDB views, behind the SQL guard and tenant scope.
**Not for:** writing data, personal identifiers (never in training data or prompts), questions outside the views.
**Known limits:** synthetic training data; accuracy is measured on the validation golden questions
(`reports/finetune/`); every answer still passes the guard before it runs.
"""


def converter(settings: dict, env=None) -> tuple[str, Path]:
    """(python, llama.cpp dir) for convert_hf_to_gguf.py."""
    env = os.environ if env is None else env
    export = settings["export"]
    python = env.get("LLAMA_CPP_PYTHON") or export.get("python") or sys.executable
    return python, Path(env.get("LLAMA_CPP_DIR") or export.get("llama_cpp_dir") or "llama.cpp")


def plan(run_dir: Path, settings: dict, env=None) -> list[dict]:
    export = settings["export"]
    python, llama = converter(settings, env)
    steps = [
        {"step": "merge", "python": True, "out": str(run_dir / "merged")},
        {"step": "gguf", "cmd": [python, str(llama / "convert_hf_to_gguf.py"), str(run_dir / "merged"),
                                 "--outtype", export["outtype"], "--outfile", str(run_dir / "model.gguf")]},
    ]
    if export.get("quantize_to"):
        steps[-1]["cmd"][-1] = str(run_dir / "model-full.gguf")
        steps.append({"step": "quant", "cmd": [str(llama / "build" / "bin" / "llama-quantize"),
                                               str(run_dir / "model-full.gguf"), str(run_dir / "model.gguf"),
                                               export["quantize_to"]]})
    steps.append({"step": "files", "python": True, "out": str(run_dir / "Modelfile")})
    steps.append({"step": "ollama", "cmd": ["ollama", "create", export["ollama_name"], "-f",
                                            str(run_dir / "Modelfile")], "optional": True})
    return steps


def export(params: dict, run_dir, *, dry_run: bool = False, runner=subprocess.run, merge=merge_adapter,
           env=None) -> dict:
    settings = finetune_settings(params)
    run_dir = Path(run_dir)
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    steps = plan(run_dir, settings, env)
    if dry_run:
        return {"run_dir": str(run_dir), "dry_run": True, "steps": steps}
    if not (run_dir / "adapter").exists() and not (run_dir / "merged").exists():
        raise FileNotFoundError(f"{run_dir / 'adapter'} not found: train first")
    done = []
    for step in steps:
        if step["step"] == "merge":
            if (run_dir / "merged" / "config.json").exists():
                step = {**step, "skipped": "already merged by the training job"}
            else:
                merge(run["base_model"], run_dir / "adapter", run_dir / "merged")
        elif step["step"] == "files":
            (run_dir / "Modelfile").write_text(MODELFILE, encoding="utf-8")
            (run_dir / "model_card.md").write_text(model_card(run, settings, settings["export"]["ollama_name"]),
                                                   encoding="utf-8")
        elif step.get("optional") and shutil.which(step["cmd"][0]) is None:
            step = {**step, "skipped": "not installed"}
        else:
            if step["step"] == "gguf" and not Path(step["cmd"][1]).exists():
                raise FileNotFoundError(f"{step['cmd'][1]} not found: set LLAMA_CPP_DIR to a llama.cpp checkout")
            result = runner(step["cmd"], check=False)
            if result.returncode != 0:
                raise RuntimeError(f"export step {step['step']} failed ({result.returncode}): {' '.join(step['cmd'])}")
        done.append(step)
    return {"run_dir": str(run_dir), "dry_run": False, "steps": done, "model": str(run_dir / "model.gguf"),
            "upload": f"gcloud storage cp {run_dir}/model.gguf {run_dir}/Modelfile {run_dir}/model_card.md "
                      f"{run_dir}/run.json gs://<bucket>/uploads/{run_dir.name}/"}


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description="Export a fine-tuned model to GGUF + Modelfile for Ollama")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    result = export(load_params(args.params), args.run_dir, dry_run=args.dry_run)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":  # pragma: no cover
    main()
