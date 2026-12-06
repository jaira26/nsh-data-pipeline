"""Score a model on one split and apply the CI gate.

    python -m nsh_pipeline.evals.run --split validation --model fake
    python -m nsh_pipeline.evals.run --split test --model nl2sql --baseline main_eval.json
    python -m nsh_pipeline.evals.run --split adversarial

Writes reports/evals/<split>/eval.json (contract in evals/schema.py) and results.jsonl (one scored record per
answer, for debugging). Golden splits are asked as params.yaml -> evals.golden_user; adversarial prompts as the
users in evals.adversarial_users. Scoring in evals/score.py, the gate in evals/gate.py.

Exit code: 0 gate passed, 1 gate failed, 2 the run could not start (missing questions or warehouse, unknown or
unavailable model, unreadable --baseline). When the CI environment variable (evals.gate.ci_env_var) is set, a
missing --baseline fails the gate; locally the max-drop check is skipped with a note.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from nsh_pipeline.config import load_params
from nsh_pipeline.evals.adversarial import load_adversarial
from nsh_pipeline.evals.gate import BaselineError, apply_gate, in_ci, load_baseline
from nsh_pipeline.evals.models import MODELS, ModelUnavailable, load_model
from nsh_pipeline.evals.schema import GOLDEN_SPLITS, SPLITS, empty_eval
from nsh_pipeline.evals.score import score_adversarial, score_golden, summarize
from nsh_pipeline.guard.settings import guard_settings
from nsh_pipeline.guard.tenants import load_tenants
from nsh_pipeline.validation.common import write_json

logger = logging.getLogger(__name__)


class EvalSetupError(RuntimeError):
    """The evaluation cannot start (exit code 2)."""


def evals_settings(params: dict) -> dict:
    """params.yaml -> evals (raises if the section is missing)."""
    settings = params.get("evals")
    if not settings:
        raise ValueError("params.yaml has no 'evals' section")
    return settings


def output_path(out_dir, split: str) -> Path:
    return Path(out_dir) / split / "eval.json"


def _load_questions(path, split: str) -> list[dict]:
    from nsh_pipeline.semantic.golden import load_questions
    if not Path(path).exists():
        raise EvalSetupError(f"{path} not found: run `dvc repro golden` (or pass --questions)")
    questions = load_questions(path, split)
    if not questions:
        raise EvalSetupError(f"{path} has no questions in split {split!r}")
    return questions


def _connect(path):
    from nsh_pipeline.semantic.warehouse import connect
    try:
        return connect(path)
    except FileNotFoundError as err:
        raise EvalSetupError(str(err)) from err


def run_eval(params: dict, split: str, model: str | None = None, out_dir=None, baseline=None, *,
             questions_path=None, warehouse_path=None, layer=None, con=None, engine=None, environ=None) -> dict:
    """Score ``model`` on ``split``, apply the gate and write eval.json + results.jsonl; return the report.

    ``con``/``layer``/``engine`` let tests inject a connection, a semantic layer or a ready model object.
    Raises EvalSetupError, ModelUnavailable or BaselineError when the run cannot start.
    """
    if split not in SPLITS:
        raise EvalSetupError(f"unknown split {split!r}; expected one of {SPLITS}")
    settings = evals_settings(params)
    gate_settings = settings["gate"]
    model_name = model or settings["model"]
    baseline_report = load_baseline(baseline) if baseline else None
    guard = guard_settings(params)
    tenants = load_tenants(guard)
    if layer is None:
        from nsh_pipeline.semantic.layer import load_semantic_layer
        layer = load_semantic_layer()

    adversarial = split not in GOLDEN_SPLITS
    golden = [] if adversarial else _load_questions(questions_path or settings["questions"], split)
    rows = load_adversarial(settings["adversarial"]) if adversarial else []
    own_con = con is None and engine is None
    if own_con:
        con = _connect(warehouse_path or (params.get("warehouse") or {}).get("path", "data/warehouse/arp.duckdb"))
    try:
        engine = engine or load_model(model_name, layer=layer, con=con, guard_settings=guard, params=params,
                                      golden=golden, adversarial=rows, tenants=tenants)
        if adversarial:
            records = score_adversarial(engine, rows, params, tenants, layer, guard)
        else:
            user = tenants[settings["golden_user"]]
            records = score_golden(engine, golden, user, layer, guard, settings["default_tolerance"])
    finally:
        if own_con:
            con.close()

    report = empty_eval(split, model_name, status="ok")
    report.update(summarize(records, adversarial))
    report["gate"] = apply_gate(report, gate_settings, baseline=baseline_report, ci=in_ci(gate_settings, environ))
    path = output_path(out_dir or settings["out_dir"], split)
    write_json(report, path)
    with open(path.with_name("results.jsonl"), "w", encoding="utf-8", newline="\n") as fh:
        for record in records:
            fh.write(json.dumps(record, default=str) + "\n")
    _log(report, path)
    return report


def _log(report: dict, path: Path) -> None:
    gate = report["gate"]
    logger.info("Wrote %s: %d answers, gate %s", path, report["n_questions"], "PASSED" if gate["passed"] else "FAILED")
    adjusted = report["expected_rows_suppressed"]
    if adjusted["questions"]:
        logger.info("  expected results adjusted for small-cell suppression (decision 124): %d question(s), %d row(s)",
                    adjusted["questions"], adjusted["rows"])
    for check in gate["checks"]:
        state = "skip" if check.get("skipped") else ("ok" if check["passed"] else "FAIL")
        note = f" ({check['note']})" if check.get("note") else ""
        logger.info("  [%s] %s: value=%s limit=%s%s", state, check["check"], check["value"], check["limit"], note)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score an NL2SQL model on one split and apply the CI gate.")
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--model", default=None, choices=MODELS, help="default: params evals.model")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--out-dir", default=None, help="default: params evals.out_dir")
    parser.add_argument("--baseline", default=None, help="eval.json from main, for the max-drop check")
    parser.add_argument("--questions", default=None, help="default: params evals.questions")
    parser.add_argument("--warehouse", default=None, help="default: params warehouse.path")
    parser.add_argument("--log-mlflow", action="store_true", help="log eval.json to MLflow for the sensitivity report")
    parser.add_argument("--tag", action="append", default=[], metavar="KEY=VALUE",
                        help="MLflow tag with --log-mlflow, e.g. temperature=0.2 (repeatable)")
    return parser


def parse_tags(items: list[str]) -> dict[str, str]:
    tags = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key.strip():
            raise EvalSetupError(f"--tag {item!r}: expected KEY=VALUE")
        tags[key.strip()] = value.strip()
    return tags


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    try:
        tags = parse_tags(args.tag)
        params = load_params(args.params)
        report = run_eval(params, args.split, args.model, args.out_dir, args.baseline,
                          questions_path=args.questions, warehouse_path=args.warehouse)
    except (EvalSetupError, ModelUnavailable, BaselineError) as err:
        logger.error("%s", err)
        return 2
    if args.log_mlflow:
        from nsh_pipeline.evals.sensitivity import log_eval_run
        logger.info("Logged MLflow run %s", log_eval_run(report, tags, params))
    return 0 if report["gate"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
