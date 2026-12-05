"""Small hyperparameter search: each trial in params.yaml -> finetune.search is trained, then scored by the
real engine on the VALIDATION golden questions (execution accuracy). The best trial wins; ties go to the
lower eval loss. Every trial is an MLflow run tagged with its trial number.

    python -m nsh_pipeline.finetune.tune --params params.yaml [--quick] [--limit 60]
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from nsh_pipeline.config import load_params
from nsh_pipeline.finetune.evaluate import evaluate_engine
from nsh_pipeline.finetune.settings import apply_trial, finetune_settings
from nsh_pipeline.finetune.train import train
from nsh_pipeline.nl2sql.engine import NL2SQLEngine, dev_examples, nl2sql_settings, raj_guard_settings
from nsh_pipeline.semantic.golden import load_questions
from nsh_pipeline.semantic.layer import load_semantic_layer

logger = logging.getLogger(__name__)


def hf_client(base_model: str, adapter_dir):  # pragma: no cover (needs the ML stack)
    from nsh_pipeline.finetune.hf import HFClient
    return HFClient(base_model, adapter_dir)


def tune(params: dict, *, quick: bool = False, limit: int | None = None, train_fn=train, client_factory=hf_client,
         out_dir=None) -> dict:
    settings = finetune_settings(params)
    nl2sql = nl2sql_settings(params)
    layer = load_semantic_layer()
    questions = load_questions(nl2sql["examples"], split=settings["eval_split"])
    out_dir = Path(out_dir or settings["output_dir"]) / "tuning"
    trials = []
    for i, trial in enumerate(settings["search"]):
        trial_settings = apply_trial(settings, trial)
        run = train_fn(params, settings=trial_settings, quick=quick, output_dir=out_dir / f"trial-{i}")
        engine = NL2SQLEngine(client_factory(run["base_model"], Path(run["output_dir"]) / "adapter"), layer,
                              nl2sql["warehouse"], settings=nl2sql, examples=dev_examples(nl2sql),
                              guard_settings=raj_guard_settings(params))
        scores = evaluate_engine(engine, questions, limit or settings["eval_limit"])
        trials.append({"trial": i, "overrides": trial, "output_dir": run["output_dir"],
                       "mlflow_run_id": run.get("mlflow_run_id"), "eval_loss": run["metrics"].get("eval_loss"),
                       **{k: scores[k] for k in ("accuracy", "valid_sql_rate", "latency_p95_ms")}})
        logger.info("Trial %d %s: accuracy %.3f", i, trial, scores["accuracy"])
    best = max(trials, key=lambda t: (t["accuracy"], -(t["eval_loss"] or 0.0)))
    report = {"split": settings["eval_split"], "questions": len(questions), "trials": trials, "best": best}
    reports = Path(settings["reports_dir"])
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "tuning.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description="LoRA hyperparameter search")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="validation questions per trial")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    report = tune(load_params(args.params), quick=args.quick, limit=args.limit)
    print(json.dumps(report["best"], indent=2, default=str))
    return report


if __name__ == "__main__":  # pragma: no cover
    main()
