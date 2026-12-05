"""LLM sensitivity report: how execution accuracy (and friends) move with each generation setting, read from MLflow.

    python -m nsh_pipeline.evals.sensitivity                    # -> reports/llm_validation/sensitivity.{json,md}
    python -m nsh_pipeline.evals.run --split validation --model nl2sql --log-mlflow \
        --tag temperature=0.2 --tag few_shot_k=4 --tag prompt_version=p3 --tag lora_rank=16   # logs one run

Runs: the MLflow experiment params.yaml -> evals.sensitivity.experiment, filtered by run_filter (default
tags.stage = 'llm_eval'). Each factor (temperature, few_shot_k, prompt_version, lora_rank) is read from the run's
tags, else its params; metrics from the run's metrics (eval.json names). Per factor: every level's run count and
mean metrics, and the spread (best - worst level mean) of the primary metric; factors are ranked by spread. This is
a one-factor-at-a-time view: levels of one factor are averaged over the others (decision 137).

No store, no experiment or no runs -> status "no_runs" with the reason, exit 0 (never a crash): until Kalpan's
fine-tuning and prompt runs are logged, the report says so.
"""
from __future__ import annotations

import argparse
import logging
import os
from collections import defaultdict
from pathlib import Path

from nsh_pipeline.config import load_params
from nsh_pipeline.validation.common import write_json

logger = logging.getLogger(__name__)

DEFAULTS = {
    "tracking_uri": "sqlite:///mlflow.db",
    "experiment": "nsh-llm",
    "run_filter": "tags.stage = 'llm_eval'",
    "factors": ["temperature", "few_shot_k", "prompt_version", "lora_rank"],
    "metrics": ["execution_accuracy", "plan_accuracy", "valid_sql_rate", "latency_p95"],
    "primary_metric": "execution_accuracy",
    "out_dir": "reports/llm_validation",
}
EVAL_METRICS = ("execution_accuracy", "plan_accuracy", "valid_sql_rate", "success_rate", "clarification_rate",
                "refusal_rate", "phi_leaks", "tenant_leaks", "latency_p50", "latency_p95", "adversarial_pass_rate")


def sensitivity_settings(params: dict) -> dict:
    settings = {**DEFAULTS, **((params.get("evals") or {}).get("sensitivity") or {})}
    settings["tracking_uri"] = os.environ.get("MLFLOW_TRACKING_URI") or settings["tracking_uri"]
    return settings


def _store_missing(uri: str) -> bool:
    return uri.startswith("sqlite:///") and not Path(uri.removeprefix("sqlite:///")).exists()


def fetch_runs(settings: dict) -> tuple[list[dict], str | None]:
    """[{factors..., metrics...}] from MLflow, or ([], reason)."""
    uri = settings["tracking_uri"]
    if _store_missing(uri):
        return [], f"no MLflow store at {uri}"
    try:
        from mlflow.tracking import MlflowClient
        client = MlflowClient(tracking_uri=uri)
        experiment = client.get_experiment_by_name(settings["experiment"])
        if experiment is None:
            return [], f"MLflow experiment {settings['experiment']!r} not found at {uri}"
        runs, token = [], None
        while True:
            page = client.search_runs([experiment.experiment_id], filter_string=settings["run_filter"] or "",
                                      max_results=1000, page_token=token)
            runs.extend(page)
            token = page.token
            if not token:
                break
    except Exception as err:  # noqa: BLE001 - an unreachable store degrades the report, never the pipeline
        return [], f"could not read MLflow runs from {uri}: {type(err).__name__}: {err}"
    rows = []
    for run in runs:
        tags, run_params, metrics = run.data.tags, run.data.params, run.data.metrics
        row = {"run_id": run.info.run_id}
        for factor in settings["factors"]:
            row[factor] = tags.get(factor, run_params.get(factor))
        for metric in settings["metrics"]:
            row[metric] = metrics.get(metric)
        rows.append(row)
    if not rows:
        return [], f"no runs in experiment {settings['experiment']!r} matching {settings['run_filter']!r}"
    return rows, None


def _level_sort_key(value):
    try:
        return (0, float(value), "")
    except (TypeError, ValueError):
        return (1, 0.0, str(value))


def summarize(rows: list[dict], settings: dict) -> dict:
    primary = settings["primary_metric"]
    factors = {}
    for factor in settings["factors"]:
        groups = defaultdict(list)
        for row in rows:
            if row.get(factor) is not None:
                groups[str(row[factor])].append(row)
        levels = {}
        for level in sorted(groups, key=_level_sort_key):
            group = groups[level]
            levels[level] = {"n": len(group)}
            for metric in settings["metrics"]:
                values = [r[metric] for r in group if r.get(metric) is not None]
                levels[level][metric] = round(sum(values) / len(values), 4) if values else None
        means = {lvl: v[primary] for lvl, v in levels.items() if v.get(primary) is not None}
        factors[factor] = {
            "levels": levels, "runs": sum(v["n"] for v in levels.values()),
            "spread": round(max(means.values()) - min(means.values()), 4) if len(means) > 1 else None,
            "best_level": max(means, key=means.get) if means else None,
            "note": None if len(levels) > 1 else "fewer than two levels logged: no sensitivity can be read",
        }
    ranking = sorted((f for f in factors if factors[f]["spread"] is not None), key=lambda f: -factors[f]["spread"])
    return {"factors": factors, "ranking": ranking}


def to_markdown(report: dict) -> str:
    lines = ["# LLM sensitivity", ""]
    if report["status"] != "ok":
        return "\n".join(lines + [f"No sensitivity runs yet: {report['message']}.", ""])
    primary = report["primary_metric"]
    lines += [f"{report['n_runs']} MLflow runs from experiment `{report['experiment']}`. Primary metric: `{primary}`.",
              "", "| Factor | Spread | Best level | Runs |", "|---|---|---|---|"]
    for factor, info in report["factors"].items():
        spread = "n/a" if info["spread"] is None else f"{info['spread']:.3f}"
        lines.append(f"| {factor} | {spread} | {info['best_level']} | {info['runs']} |")
    for factor, info in report["factors"].items():
        metrics = report["metrics"]
        lines += ["", f"## {factor}", "", "| Level | n | " + " | ".join(metrics) + " |",
                  "|---|---|" + "---|" * len(metrics)]
        for level, values in info["levels"].items():
            cells = ["" if values[m] is None else f"{values[m]:g}" for m in metrics]
            lines.append(f"| {level} | {values['n']} | " + " | ".join(cells) + " |")
        if info["note"]:
            lines += ["", f"_{info['note']}_"]
    return "\n".join(lines) + "\n"


def build_report(params: dict, out_dir=None) -> dict:
    settings = sensitivity_settings(params)
    rows, problem = fetch_runs(settings)
    report = {"status": "ok" if rows else "no_runs", "message": problem, "experiment": settings["experiment"],
              "tracking_uri": settings["tracking_uri"], "run_filter": settings["run_filter"], "n_runs": len(rows),
              "primary_metric": settings["primary_metric"], "metrics": settings["metrics"], "factors": {},
              "ranking": []}
    if rows:
        report.update(summarize(rows, settings))
    else:
        logger.warning("Sensitivity report: %s", problem)
    out_dir = Path(out_dir or settings["out_dir"])
    write_json(report, out_dir / "sensitivity.json")
    (out_dir / "sensitivity.md").write_text(to_markdown(report), encoding="utf-8")
    logger.info("Wrote %s (%s, %d runs)", out_dir / "sensitivity.json", report["status"], len(rows))
    return report


def log_eval_run(report: dict, tags: dict[str, str], params: dict) -> str:
    """Log one eval.json to MLflow (tags.stage = llm_eval plus the factor tags); returns the run id."""
    import mlflow
    settings = sensitivity_settings(params)
    uri = settings["tracking_uri"]
    if uri.startswith("sqlite:///"):
        Path(uri.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(settings["experiment"])
    with mlflow.start_run() as run:
        mlflow.set_tags({"stage": "llm_eval", "split": report["split"], "model": report["model"], **tags})
        mlflow.log_metrics({m: float(report[m]) for m in EVAL_METRICS if isinstance(report.get(m), (int, float))})
        return run.info.run_id


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="LLM sensitivity report from MLflow runs.")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--out-dir", default=None, help="default: params evals.sensitivity.out_dir")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    build_report(load_params(args.params), args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
