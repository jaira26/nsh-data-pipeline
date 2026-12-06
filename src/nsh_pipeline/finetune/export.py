"""Fine-tuned adapter -> the model Ollama serves.

    python -m nsh_pipeline.finetune.export --params params.yaml --run-dir models/llm/<run> [--dry-run]

Steps (each one checked; --dry-run prints the plan). export.method "ollama" (default, needs only Ollama running):
  1. merge   the LoRA adapter into the base model in 16-bit -> <run>/merged/ (skipped when the Vertex AI job
             already merged it: `finetune.train --merge`)
  2. files   Modelfile.import (FROM ./merged), model_card.md (base, data, metrics, limits)
  3. import  `ollama create <name> -f Modelfile.import --quantize q4_K_M`: Ollama converts and quantizes
  4. gguf    copy the quantized weights out of Ollama -> <run>/model.gguf (~1 GB for 1.5B) and write <run>/Modelfile
             (FROM ./model.gguf + the chat template Ollama read from the model + temperature 0, fixed seed)
export.method "llama_cpp": merge, convert_hf_to_gguf.py, llama-quantize, Modelfile, optional `ollama create`.
The bundle (model.gguf, Modelfile, model_card.md, run.json) is what docker-compose.llm.yaml, Dockerfile.llm and
the registry (finetune.publish) use.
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

PARAMETERS = """PARAMETER temperature 0
PARAMETER seed 42
PARAMETER num_ctx 4096
"""
MODELFILE = "FROM ./model.gguf\n" + PARAMETERS


def ollama_quant(quantization: str) -> str:
    """Q4_K_M -> q4_K_M (Ollama's spelling)."""
    return "q" + quantization[1:] if quantization[:1] in "Qq" else quantization


def modelfile_from_show(show: str) -> tuple[str | None, str]:
    """`ollama show <name> --modelfile` -> (the weights blob path, a Modelfile using ./model.gguf instead).

    Keeps TEMPLATE / SYSTEM / PARAMETER lines exactly as Ollama wrote them (the chat template matters)."""
    blob, kept = None, []
    for line in show.splitlines():
        if line.startswith("FROM ") and blob is None and ("/" in line or "\\" in line):
            blob = line[len("FROM "):].strip()
            continue
        if line.startswith("#") or line.startswith("FROM "):
            continue
        kept.append(line)
    body = "\n".join(kept).strip()
    extra = [p for p in PARAMETERS.splitlines() if p.split()[1] not in body]
    return blob, "FROM ./model.gguf\n" + body + ("\n" + "\n".join(extra) if extra else "") + "\n"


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
| Quantization | {settings['export']['quantization']} GGUF, served by Ollama (`{name}`) |
| Train / eval loss | {metrics.get('train_loss')} / {metrics.get('eval_loss')} |
| MLflow run | `{run.get('mlflow_run_id')}` |

**Intended use:** read-only SQL over the governed DuckDB views, behind the SQL guard and tenant scope.
**Not for:** writing data, personal identifiers (never in training data or prompts), questions outside the views.
**Known limits:** synthetic training data; accuracy is measured on the validation golden questions
(`reports/finetune/selection.json`); every answer still passes the guard before it runs.
"""


def plan(run_dir: Path, settings: dict, base_model: str) -> list[dict]:
    export_settings = settings["export"]
    quant, name = export_settings["quantization"], export_settings["ollama_name"]
    if export_settings.get("method", "ollama") == "ollama":
        return [
            {"step": "merge", "python": True, "out": str(run_dir / "merged")},
            {"step": "files", "python": True, "out": str(run_dir / "Modelfile.import")},
            {"step": "import", "cmd": ["ollama", "create", name, "-f", str(run_dir / "Modelfile.import"),
                                       "--quantize", ollama_quant(quant)]},
            {"step": "gguf", "cmd": ["ollama", "show", name, "--modelfile"], "out": str(run_dir / "model.gguf")},
        ]
    llama = Path(export_settings["llama_cpp_dir"] or ".")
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


def method_needs_ollama(settings: dict) -> bool:
    return settings["export"].get("method", "ollama") == "ollama"


def export(params: dict, run_dir, *, dry_run: bool = False, runner=subprocess.run, merge=merge_adapter) -> dict:
    settings = finetune_settings(params)
    run_dir = Path(run_dir)
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    steps = plan(run_dir, settings, run["base_model"])
    done = []
    if dry_run:
        return {"run_dir": str(run_dir), "dry_run": True, "steps": steps}
    if not (run_dir / "adapter").exists() and not (run_dir / "merged").exists():
        raise FileNotFoundError(f"{run_dir / 'adapter'} not found: train first")
    if method_needs_ollama(settings) and shutil.which("ollama") is None:
        raise RuntimeError("Ollama is not installed: brew install ollama && brew services start ollama")
    method = settings["export"].get("method", "ollama")
    for step in steps:
        if step["step"] == "merge":
            if (run_dir / "merged" / "config.json").exists():
                step = {**step, "skipped": "already merged by the training job"}
            else:
                merge(run["base_model"], run_dir / "adapter", run_dir / "merged")
        elif step["step"] == "files":
            if method == "ollama":
                (run_dir / "Modelfile.import").write_text("FROM ./merged\n" + PARAMETERS, encoding="utf-8")
            else:
                (run_dir / "Modelfile").write_text(MODELFILE, encoding="utf-8")
            (run_dir / "model_card.md").write_text(model_card(run, settings, settings["export"]["ollama_name"]),
                                                   encoding="utf-8")
        elif step["step"] == "gguf" and method == "ollama":
            result = runner(step["cmd"], check=False, capture_output=True, text=True)
            blob, modelfile = modelfile_from_show(result.stdout or "")
            if result.returncode != 0 or not blob or not Path(blob).exists():
                raise RuntimeError(f"could not find the quantized weights via {' '.join(step['cmd'])}")
            shutil.copyfile(blob, run_dir / "model.gguf")
            (run_dir / "Modelfile").write_text(modelfile, encoding="utf-8")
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
