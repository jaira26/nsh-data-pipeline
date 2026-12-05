"""One command for the automatic LLM retraining loop (Hiral's monitor-and-retrain workflow calls it).

    python -m nsh_pipeline.finetune.retrain --params params.yaml --through 2025-06 [--dry-run]

  1. data      warehouse through the month, golden questions, fine-tuning pairs (the DVC stages' commands)
  2. examples  chat examples in the engine's prompt format (finetune.dataset)
  3. train     QLoRA, warm-started from the production adapter when one is given (--init-adapter);
               on Vertex AI by default, or here with --local
  4. export    adapter -> quantized GGUF -> Ollama model
  5. select    the new model vs production on validation (finetune.select): promote only if better
Writes reports/finetune/retrain.json: steps run, the selection decision, and the candidate to register. It
never deploys: the workflow registers and deploys only when `promote` is true and the CI gates pass.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from nsh_pipeline.config import load_params
from nsh_pipeline.finetune.settings import finetune_settings

PY = sys.executable


def plan(through: str | None, *, local: bool, init_adapter: str | None, run_dir: str, production: str | None,
         skip_data: bool = False, params_path: str = "params.yaml") -> list[dict]:
    p = ["--params", params_path]
    steps = [] if skip_data else [
        {"step": "warehouse", "cmd": [PY, "-m", "nsh_pipeline.semantic.warehouse", *p,
                                      *(["--through", through] if through else [])]},
        {"step": "golden", "cmd": [PY, "-m", "nsh_pipeline.semantic.golden", *p]},
        {"step": "finetune_data", "cmd": [PY, "-m", "nsh_pipeline.semantic.finetune_data", *p]},
    ]
    steps.append({"step": "examples", "cmd": [PY, "-m", "nsh_pipeline.finetune.dataset", *p]})
    warm = ["--init-adapter", init_adapter] if init_adapter else []
    if local:
        steps.append({"step": "train", "cmd": [PY, "-m", "nsh_pipeline.finetune.train", *p, "--output-dir", run_dir,
                                               *warm]})
        steps.append({"step": "export", "cmd": [PY, "-m", "nsh_pipeline.finetune.export", *p, "--run-dir", run_dir]})
    else:
        extra = " ".join(["--output-dir", run_dir, *warm])
        steps.append({"step": "train", "cmd": [PY, "-m", "nsh_pipeline.finetune.vertex", *p, "--command", "train",
                                               "--args", extra]})
    steps.append({"step": "select", "cmd": [PY, "-m", "nsh_pipeline.finetune.select", *p,
                                            *(["--production", production] if production else [])]})
    return steps


def retrain(params: dict, *, through: str | None = None, local: bool = False, init_adapter: str | None = None,
            production: str | None = None, dry_run: bool = False, skip_data: bool = False,
            params_path: str = "params.yaml", runner=subprocess.run) -> dict:
    settings = finetune_settings(params)
    run_dir = str(Path(settings["output_dir"]) / f"retrain-{time.strftime('%Y%m%d-%H%M%S')}")
    steps = plan(through, local=local, init_adapter=init_adapter, run_dir=run_dir, production=production,
                 skip_data=skip_data, params_path=params_path)
    report = {"through": through, "run_dir": run_dir, "local": local, "init_adapter": init_adapter,
              "production": production, "dry_run": dry_run, "steps": [], "status": "planned" if dry_run else "ok"}
    if not dry_run:
        for step in steps:
            started = time.perf_counter()
            code = runner(step["cmd"], check=False).returncode
            report["steps"].append({"step": step["step"], "returncode": code,
                                    "seconds": round(time.perf_counter() - started, 1)})
            if code != 0:
                report["status"] = f"failed at {step['step']}"
                break
        selection = Path(settings["reports_dir"]) / "selection.json"
        if report["status"] == "ok" and selection.exists():
            decision = json.loads(selection.read_text(encoding="utf-8"))
            report.update(promote=decision.get("promote", False), candidate=decision.get("selected_model"),
                          reason=decision.get("reason"))
    else:
        report["steps"] = [{"step": s["step"], "cmd": " ".join(s["cmd"])} for s in steps]
    out = Path(settings["reports_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "retrain.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description="Retrain the text-to-SQL model on the latest data")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--through", default=None, help="last month of data, YYYY-MM")
    parser.add_argument("--local", action="store_true", help="train here instead of on Vertex AI")
    parser.add_argument("--init-adapter", default=None, help="production adapter to warm-start from")
    parser.add_argument("--production", default=None, help="production Ollama model, for the comparison")
    parser.add_argument("--skip-data", action="store_true", help="data already refreshed (DVC)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    report = retrain(load_params(args.params), through=args.through, local=args.local,
                     init_adapter=args.init_adapter, production=args.production, dry_run=args.dry_run,
                     skip_data=args.skip_data, params_path=args.params)
    print(json.dumps(report, indent=2))
    if report["status"] not in ("ok", "planned"):
        raise SystemExit(1)
    return report


if __name__ == "__main__":  # pragma: no cover
    main()
