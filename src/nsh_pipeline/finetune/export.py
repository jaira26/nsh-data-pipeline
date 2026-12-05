"""Fine-tuned adapter -> the model Ollama serves.

    python -m nsh_pipeline.finetune.export --params params.yaml --run-dir models/llm/<run> [--dry-run]

Steps (each one checked; --dry-run prints the plan):
  1. merge   the LoRA adapter into the base model in 16-bit (peft merge_and_unload) -> <run>/merged/
  2. gguf    llama.cpp convert_hf_to_gguf.py -> <run>/model-f16.gguf
  3. quant   llama-quantize to Q4_K_M -> <run>/model.gguf (what Cloud Run serves: ~4.7 GB for 7B)
  4. files   Ollama Modelfile (temperature 0, fixed seed) and model_card.md (base, data, metrics, limits)
  5. ollama  `ollama create <name> -f Modelfile` when Ollama is installed (local testing)
The bundle (model.gguf, Modelfile, model_card.md, run.json) is what Hiral's registry stores.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from nsh_pipeline.config import load_params
from nsh_pipeline.finetune.settings import finetune_settings
from nsh_pipeline.nl2sql.prompt import PROMPT_VERSION

MODELFILE = """FROM ./model.gguf
PARAMETER temperature 0
PARAMETER seed 42
PARAMETER num_ctx 4096
"""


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
    return f"""# {name}

Fine-tuned text-to-SQL model for the NSH Agentic Reporting Platform.

| | |
|---|---|
| Base model | `{run.get('base_model')}` (open source) |
| Method | QLoRA: 4-bit NF4 base, LoRA r={run['lora']['r']}, alpha={run['lora']['alpha']} on attention + MLP |
| Training data | {train_n} chat examples (question → SQL over governed views, plus refusals); validation {val_n} |
| Prompt version | `{PROMPT_VERSION}` (identical at training and inference) |
| Quantization | {settings['export']['quantization']} GGUF, served by Ollama |
| Train / eval loss | {metrics.get('train_loss')} / {metrics.get('eval_loss')} |
| MLflow run | `{run.get('mlflow_run_id')}` |

**Intended use:** read-only SQL over the governed DuckDB views, behind the SQL guard and tenant scope.
**Not for:** writing data, personal identifiers (never in training data or prompts), questions outside the views.
**Known limits:** synthetic training data; accuracy is measured on the validation golden questions
(`reports/finetune/selection.json`); every answer still passes the guard before it runs.
"""


def plan(run_dir: Path, settings: dict, base_model: str) -> list[dict]:
    llama = Path(settings["export"]["llama_cpp_dir"] or ".")
    quant = settings["export"]["quantization"]
    return [
        {"step": "merge", "python": True, "out": str(run_dir / "merged")},
        {"step": "gguf", "cmd": [sys.executable, str(llama / "convert_hf_to_gguf.py"), str(run_dir / "merged"),
                                 "--outtype", "f16", "--outfile", str(run_dir / "model-f16.gguf")]},
        {"step": "quant", "cmd": [str(llama / "build" / "bin" / "llama-quantize"), str(run_dir / "model-f16.gguf"),
                                  str(run_dir / "model.gguf"), quant]},
        {"step": "files", "python": True, "out": str(run_dir / "Modelfile")},
        {"step": "ollama", "cmd": ["ollama", "create", settings["export"]["ollama_name"], "-f",
                                   str(run_dir / "Modelfile")], "optional": True},
    ]


def export(params: dict, run_dir, *, dry_run: bool = False, runner=subprocess.run, merge=merge_adapter) -> dict:
    settings = finetune_settings(params)
    run_dir = Path(run_dir)
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    steps = plan(run_dir, settings, run["base_model"])
    done = []
    if dry_run:
        return {"run_dir": str(run_dir), "dry_run": True, "steps": steps}
    if not (run_dir / "adapter").exists():
        raise FileNotFoundError(f"{run_dir / 'adapter'} not found: train first")
    for step in steps:
        if step["step"] == "merge":
            merge(run["base_model"], run_dir / "adapter", run_dir / "merged")
        elif step["step"] == "files":
            (run_dir / "Modelfile").write_text(MODELFILE, encoding="utf-8")
            (run_dir / "model_card.md").write_text(model_card(run, settings, settings["export"]["ollama_name"]),
                                                   encoding="utf-8")
        elif step.get("optional") and shutil.which(step["cmd"][0]) is None:
            step = {**step, "skipped": "not installed"}
        else:
            result = runner(step["cmd"], check=False)
            if result.returncode != 0:
                raise RuntimeError(f"export step {step['step']} failed ({result.returncode}): {' '.join(step['cmd'])}")
        done.append(step)
    return {"run_dir": str(run_dir), "dry_run": False, "steps": done, "model": str(run_dir / "model.gguf")}


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description="Export a fine-tuned adapter to a quantized Ollama model")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    result = export(load_params(args.params), args.run_dir, dry_run=args.dry_run)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":  # pragma: no cover
    main()
