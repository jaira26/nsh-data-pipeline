"""Model selection: every candidate (untuned open-source baselines and fine-tuned versions) answers the
VALIDATION golden questions through the same engine; the most accurate one within the latency budget wins.

    python -m nsh_pipeline.finetune.select --params params.yaml [--limit 60] [--production nsh-sql-ft:v3]

Writes reports/finetune/selection.json (each candidate's accuracy, valid-SQL rate, p50/p95 latency, accuracy
by domain and difficulty, failures) and logs each candidate to MLflow. With --production, the selected model
only becomes the candidate when it beats production by finetune.selection.min_improvement; otherwise
production is kept. The CI eval gate and Hiral's registry act on this file.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from nsh_pipeline.config import load_params
from nsh_pipeline.finetune.evaluate import evaluate_engine
from nsh_pipeline.finetune.settings import finetune_settings
from nsh_pipeline.nl2sql.engine import NL2SQLEngine, dev_examples, nl2sql_settings, raj_guard_settings
from nsh_pipeline.nl2sql.llm import LLMError, make_client
from nsh_pipeline.semantic.golden import load_questions
from nsh_pipeline.semantic.layer import load_semantic_layer

logger = logging.getLogger(__name__)


def client_for(candidate: dict, llm_settings: dict):
    return make_client({**llm_settings, "backend": candidate.get("backend", "ollama"), "model": candidate["model"],
                        **({"base_url": candidate["base_url"]} if candidate.get("base_url") else {})})


def choose(results: list[dict], budget_ms: float) -> dict | None:
    usable = [r for r in results if r.get("error") is None]
    within = [r for r in usable if (r["latency_p95_ms"] or 0) <= budget_ms] or usable
    return max(within, key=lambda r: (r["accuracy"], -(r["latency_p95_ms"] or 0))) if within else None


def select(params: dict, *, candidates: list[dict] | None = None, limit: int | None = None,
           production: str | None = None, client_factory=client_for, log_mlflow: bool = True) -> dict:
    settings = finetune_settings(params)
    nl2sql = nl2sql_settings(params)
    layer = load_semantic_layer()
    questions = load_questions(nl2sql["examples"], split=settings["eval_split"])
    candidates = candidates or settings["selection"]["candidates"]
    guard = raj_guard_settings(params)   # the production guard, so every model is scored as it would run
    if production and production not in {c["model"] for c in candidates}:
        candidates = [*candidates, {"name": "production", "backend": "ollama", "model": production}]
    results = []
    for candidate in candidates:
        engine = NL2SQLEngine(client_factory(candidate, params.get("llm") or {}), layer, nl2sql["warehouse"],
                              settings=nl2sql, examples=dev_examples(nl2sql), guard_settings=guard)
        try:
            scores = evaluate_engine(engine, questions, limit or settings["eval_limit"])
            # a model that is not pulled or a server that is down: reported, never chosen
            error = "the model never answered (LLM errors)" if scores["questions"] and \
                scores["llm_errors"] == scores["questions"] else None
            results.append({**candidate, **scores, "error": error})
        except LLMError as exc:
            results.append({**candidate, "accuracy": 0.0, "latency_p95_ms": None, "error": str(exc)})
        logger.info("%s: accuracy %.3f", candidate["name"], results[-1]["accuracy"])
    best = choose(results, settings["selection"]["latency_budget_ms"])
    report = {"split": settings["eval_split"], "questions": len(questions[:limit] if limit else questions),
              "latency_budget_ms": settings["selection"]["latency_budget_ms"], "candidates": results,
              "selected": best and best["name"], "selected_model": best and best["model"],
              "production": production, "promote": False, "reason": "no usable candidate"}
    if best:
        prod = next((r for r in results if r["model"] == production), None)
        margin = settings["selection"]["min_improvement"]
        if prod is None:
            report.update(promote=True, reason=f"{best['name']} is the most accurate within the latency budget")
        elif best["model"] == production:
            report.update(reason="production is still the best model")
        elif best["accuracy"] > prod["accuracy"] + margin:
            report.update(promote=True, reason=f"{best['name']} beats production by "
                          f"{best['accuracy'] - prod['accuracy']:.3f}")
        else:
            report.update(reason=f"{best['name']} does not beat production by more than {margin}")
    reports = Path(settings["reports_dir"])
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "selection.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    if log_mlflow:
        _log(results, settings)
    return report


def _log(results: list[dict], settings: dict) -> None:
    import mlflow

    from nsh_pipeline.modeling.tracking import setup_mlflow

    setup_mlflow(settings["mlflow"])
    for r in results:
        with mlflow.start_run(run_name=f"select-{r['name']}"):
            mlflow.set_tags({"stage": "llm_selection", "model": r["model"]})
            mlflow.log_metrics({k: float(r[k]) for k in ("accuracy", "valid_sql_rate", "latency_p50_ms",
                                                          "latency_p95_ms") if r.get(k) is not None})


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description="Choose the best text-to-SQL model on validation")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--production", default=None, help="the Ollama model in production, to compare against")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    report = select(load_params(args.params), limit=args.limit, production=args.production,
                    log_mlflow=not args.no_mlflow)
    print(json.dumps({k: report[k] for k in ("selected", "promote", "reason")}, indent=2))
    return report


if __name__ == "__main__":  # pragma: no cover
    main()
