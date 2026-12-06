"""LLM monitoring for one month -> reports/monitoring/<period>/decision.json.

    python -m nsh_pipeline.monitoring.run --period 2025-05
    python -m nsh_pipeline.monitoring.run --period 2025-05 --scenario schema_change \
        --out-dir reports/monitoring/scenarios/schema_change

Checks (task assigner 1.4; details in monitoring/llm_checks.py):
    accuracy        the model on the golden split (monitoring.llm.eval_split) through the scenario connection, vs
                    the same model on the unchanged warehouse (or --baseline eval.json): retrain when execution or
                    plan accuracy falls more than max_accuracy_drop_points / max_plan_drop_points
    data_drift      scipy tests per monitored column, the month vs the production model's training window
                    (model card, else monitoring.reference_through; decision 131): retrain when share_drifted >
                    max_share_drifted. data_drift.rolling repeats the tests against the reference_months before the
                    month, reported only. The Evidently HTML report (training window vs month, first monitored view)
                    sits next to decision.json;
                    if Evidently fails, data_drift.evidently_report is "unavailable" with the reason
    schema_drift    governed views vs the semantic layer; any difference retrains when schema_drift_retrains
    question_drift  the month's question log (--questions-log, else a seeded sample of the golden questions,
                    proportional to their domains) vs
                    the golden mix: retrain when JS distance > max_js_distance or uncovered share > max_uncovered_share
Scenarios (params.yaml -> stream.scenarios, monitoring/scenarios.py) change the month, never the warehouse.
Exit code 0 when decision.json is written (retrain true is a result, not an error), 2 when the run cannot start.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from nsh_pipeline.config import load_params
from nsh_pipeline.monitoring import llm_checks
from nsh_pipeline.monitoring.evidently_report import drift_report
from nsh_pipeline.monitoring.reference import TrainingWindowError, clip_to_period, llm_reference_window
from nsh_pipeline.monitoring.scenarios import (
    DATA_SHIFT_VIEW,
    month_questions,
    period_seed,
    scenario_connection,
    scenario_settings,
    shift_frame,
)
from nsh_pipeline.monitoring.schema import check_period, empty_llm_decision
from nsh_pipeline.validation.common import write_json

logger = logging.getLogger(__name__)


class MonitoringSetupError(RuntimeError):
    """The monitoring run cannot start (exit code 2)."""


def monitoring_settings(params: dict) -> dict:
    """params.yaml -> monitoring (raises if the section is missing)."""
    settings = params.get("monitoring")
    if not settings:
        raise ValueError("params.yaml has no 'monitoring' section")
    return settings


def scenario_names(params: dict) -> list[str]:
    return list((params.get("stream") or {}).get("scenarios") or {})


def _read_jsonl_questions(path) -> list[str]:
    path = Path(path)
    if not path.exists():
        raise MonitoringSetupError(f"{path} not found")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r["question"] for r in rows if r.get("question")]


# ---- checks ---------------------------------------------------------------------------------------------------------
def accuracy_check(params, model_name, layer, con, baseline_con, golden, baseline_path=None) -> tuple[dict, dict]:
    """(accuracy block, model facts). Baseline from --baseline eval.json, else the unchanged warehouse."""
    from nsh_pipeline.evals.models import load_model
    from nsh_pipeline.evals.score import score_golden, summarize
    from nsh_pipeline.guard.settings import guard_settings
    from nsh_pipeline.guard.tenants import load_tenants

    guard = guard_settings(params)
    evals = params["evals"]
    user = load_tenants(guard)[evals["golden_user"]]

    def score(connection):
        model = load_model(model_name, layer=layer, con=connection, guard_settings=guard, params=params,
                           golden=golden)
        return summarize(score_golden(model, golden, user, layer, guard, evals["default_tolerance"]), False)

    current = score(con)
    if baseline_path:
        from nsh_pipeline.evals.gate import load_baseline
        base = load_baseline(baseline_path)
        source = str(baseline_path)
    elif baseline_con is None:
        base, source = current, "this run (unchanged warehouse)"
    else:
        base, source = score(baseline_con), "this run (unchanged warehouse)"

    def drop(metric):
        if current.get(metric) is None or base.get(metric) is None:
            return None
        return round((float(base[metric]) - float(current[metric])) * 100, 2)

    block = {"current": current["execution_accuracy"], "baseline": base.get("execution_accuracy"),
             "drop_points": drop("execution_accuracy"), "plan_current": current["plan_accuracy"],
             "plan_baseline": base.get("plan_accuracy"), "plan_drop_points": drop("plan_accuracy"),
             "n_questions": current["n_questions"], "split": params["monitoring"]["llm"]["eval_split"],
             "baseline_source": source, "success_rate": current["success_rate"]}
    return block, {"model_digest": current.get("model_digest"), "prompt_version": current.get("prompt_version")}


def data_drift_check(params, con, layer, period, scenario: dict, out_dir: Path, window: dict) -> dict:
    """Primary: the month vs the training window (drives the decision). Secondary: the month vs the
    reference_months before it (``rolling``, reported only)."""
    llm = params["monitoring"]["llm"]
    spec = llm["data_drift"]
    seed = int(params["monitoring"].get("seed", 42))
    p_value, min_rows = float(spec["p_value"]), int(spec["min_rows"])
    window = clip_to_period(window, period)
    observed = llm_checks.observed_schema(con)
    tests, rolling_tests, notes, rows, first = {}, {}, [], {}, None
    if window["clipped"]:
        notes.append(f"{period} overlaps the training window; the reference ends {window['end']}")
    for view, columns in spec["columns"].items():
        numeric, categorical = list(columns.get("numeric") or []), list(columns.get("categorical") or [])
        present = {c for c, _ in observed.get(view, [])}
        absent = [c for c in numeric + categorical if c not in present]
        if absent:
            notes.append(f"{view}: {', '.join(absent)} not in the warehouse (see schema_drift); not tested")
        numeric, categorical = [c for c in numeric if c in present], [c for c in categorical if c in present]
        time_column = layer.view(view).time_column
        if view not in observed or time_column not in present or not (numeric or categorical):
            notes.append(f"{view}: cannot be read for data drift")
            continue
        wanted = numeric + categorical
        training = llm_checks.window_frame(con, view, time_column, wanted, window["start"], window["end"])
        recent, current, periods = llm_checks.month_frames(con, view, time_column, wanted, period,
                                                           int(llm["reference_months"]))
        if view == DATA_SHIFT_VIEW and ("amount_multiplier" in scenario or "category_shift" in scenario):
            current = shift_frame(current, scenario, period_seed(seed, period, "data_shift"))
        rows[view] = {"training": len(training), "rolling": len(recent), "current": len(current),
                      "rolling_periods": periods}
        if min(len(recent), len(current)) >= min_rows:
            rolling_tests.update(llm_checks.column_tests(recent, current, numeric, categorical, p_value,
                                                         prefix=f"{view}."))
        if min(len(training), len(current)) < min_rows:
            notes.append(f"{view}: too few rows to judge ({len(training)} training, {len(current)} current; "
                         f"min_rows {min_rows})")
            continue
        tests.update(llm_checks.column_tests(training, current, numeric, categorical, p_value, prefix=f"{view}."))
        if first is None:
            first = (training, current, numeric, categorical)
    block = llm_checks.summarize_drift(tests, float(spec["max_share_drifted"]))
    rolling = llm_checks.summarize_drift(rolling_tests, float(spec["max_share_drifted"]))
    block.update(reference=window, tests=tests, rows=rows, notes=notes,
                 rolling={**rolling, "reference_months": int(llm["reference_months"]), "tests": rolling_tests})
    if first is None:
        block.update(evidently_report="unavailable", evidently_reason="no monitored view had enough rows")
    else:
        training, current, numeric, categorical = first
        block.update(drift_report(training, current, numeric=numeric, categorical=categorical,
                                  path=out_dir / period / "evidently_data_drift.html"))
    return block


def decide(params: dict, accuracy: dict, data_drift: dict, schema: dict, questions: dict) -> list[str]:
    llm = params["monitoring"]["llm"]
    reasons = []
    if accuracy["drop_points"] is not None and accuracy["drop_points"] > llm["max_accuracy_drop_points"]:
        reasons.append(f"Execution accuracy fell {accuracy['drop_points']:g} points ({accuracy['baseline']:.1%} -> "
                       f"{accuracy['current']:.1%}), above the {llm['max_accuracy_drop_points']:g}-point limit.")
    if accuracy["plan_drop_points"] is not None and accuracy["plan_drop_points"] > llm["max_plan_drop_points"]:
        reasons.append(f"Plan accuracy fell {accuracy['plan_drop_points']:g} points ({accuracy['plan_baseline']:.1%} "
                       f"-> {accuracy['plan_current']:.1%}), above the {llm['max_plan_drop_points']:g}-point limit.")
    if data_drift["drifted"]:
        reasons.append(f"Data drift vs the training data (through {data_drift['reference']['end']}): "
                       f"{len(data_drift['drifted_columns'])} of {data_drift['n_columns']} monitored "
                       f"columns drifted ({', '.join(data_drift['drifted_columns'])}), share "
                       f"{data_drift['share_drifted']:.0%} > {llm['data_drift']['max_share_drifted']:.0%}.")
    if schema["drifted"] and llm["schema_drift_retrains"]:
        parts = []
        if schema["missing_columns"]:
            parts.append(f"{len(schema['missing_columns'])} governed column(s) missing "
                         f"({', '.join(schema['missing_columns'][:5])})")
        if schema["added_columns"]:
            parts.append(f"{len(schema['added_columns'])} added ({', '.join(schema['added_columns'][:5])})")
        if schema["type_changes"]:
            parts.append(f"{len(schema['type_changes'])} type change(s)")
        reasons.append("Schema drift against the semantic layer: " + ", ".join(parts) + ".")
    if questions["drifted"]:
        qd = llm["question_drift"]
        reasons.append(f"Question drift: domain-mix JS distance {questions['js_distance']:.2f} (limit "
                       f"{qd['max_js_distance']:.2f}), {questions['uncovered_share']:.0%} of questions match no "
                       f"governed view or glossary term (limit {qd['max_uncovered_share']:.0%}).")
    return reasons


# ---- run ------------------------------------------------------------------------------------------------------------
def run_monitoring(params: dict, period: str, scenario: str | None = None, out_dir=None, model: str | None = None, *,
                   warehouse_path=None, questions_path=None, baseline=None, questions_log=None, layer=None,
                   model_card=None) -> dict:
    """Run every check for ``period`` under ``scenario``, write decision.json and return it."""
    settings = monitoring_settings(params)
    llm = settings["llm"]
    scenario = scenario or params["stream"]["scenario"]
    if scenario not in scenario_names(params):
        raise ValueError(f"unknown scenario {scenario!r}; expected one of {scenario_names(params)}")
    check_period(period)
    scenario_cfg = scenario_settings(params, scenario)
    window = llm_reference_window(params, model_card)
    model_name = model or params["evals"]["model"]
    out_dir = Path(out_dir or settings["out_dir"])
    if layer is None:
        from nsh_pipeline.semantic.layer import load_semantic_layer
        layer = load_semantic_layer()

    questions_path = Path(questions_path or params["evals"]["questions"])
    if not questions_path.exists():
        raise MonitoringSetupError(f"{questions_path} not found: run `dvc repro golden` (or pass --questions)")
    from nsh_pipeline.semantic.golden import load_questions
    all_questions = load_questions(questions_path)
    golden = [q for q in all_questions if q["split"] == llm["eval_split"]]
    warehouse_path = Path(warehouse_path or (params.get("warehouse") or {}).get("path", "data/warehouse/arp.duckdb"))
    if not warehouse_path.exists():
        raise MonitoringSetupError(f"{warehouse_path} not found: run `dvc repro build_warehouse` (or --warehouse)")

    con, changes = scenario_connection(warehouse_path, scenario_cfg)
    baseline_con = None
    try:
        if changes and not baseline:
            from nsh_pipeline.semantic.warehouse import connect
            baseline_con = connect(warehouse_path)
        accuracy, facts = accuracy_check(params, model_name, layer, con, baseline_con, golden, baseline)
        data_drift = data_drift_check(params, con, layer, period, scenario_cfg, out_dir, window)
        schema = llm_checks.schema_drift(con, layer)
    finally:
        con.close()
        if baseline_con is not None:
            baseline_con.close()

    reference = [q["question"] for q in all_questions]
    month = (_read_jsonl_questions(questions_log) if questions_log else
             month_questions(reference, period, sample_size=int(llm["question_drift"]["sample_size"]),
                             seed=int(settings.get("seed", 42)), settings=scenario_cfg,
                             domains=[q["domain"] for q in all_questions]))
    questions = llm_checks.question_drift(month, reference, llm_checks.DomainMatcher(layer),
                                          max_js=float(llm["question_drift"]["max_js_distance"]),
                                          max_uncovered=float(llm["question_drift"]["max_uncovered_share"]))
    questions["source"] = (str(questions_log) if questions_log else
                           "seeded sample of the golden questions, proportional to their domains")

    decision = empty_llm_decision(period, model_name, scenario, status="ok")
    decision.update(facts)
    decision.update(accuracy=accuracy, data_drift=data_drift, schema_drift=schema, question_drift=questions,
                    scenario_changes=changes)
    decision["reasons"] = decide(params, accuracy, data_drift, schema, questions)
    decision["retrain"] = bool(decision["reasons"])
    path = out_dir / period / "decision.json"
    write_json(decision, path)
    logger.info("Wrote %s: scenario %s, retrain %s", path, scenario, decision["retrain"])
    for reason in decision["reasons"]:
        logger.info("  - %s", reason)
    return decision


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LLM monitoring for one month -> decision.json")
    parser.add_argument("--period", required=True, help="YYYY-MM")
    parser.add_argument("--scenario", default=None, help="default: params stream.scenario")
    parser.add_argument("--model", default=None, help="default: params evals.model")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--out-dir", default=None, help="default: params monitoring.out_dir")
    parser.add_argument("--warehouse", default=None, help="default: params warehouse.path")
    parser.add_argument("--questions", default=None, help="golden questions; default: params evals.questions")
    parser.add_argument("--baseline", default=None, help="eval.json to compare accuracy against")
    parser.add_argument("--questions-log", default=None, help="the month's asked questions (jsonl with 'question'); "
                        "in production the API audit log, the golden sample is for offline runs only")
    parser.add_argument("--model-card", default=None, help="production model card with train_window / "
                        "trained_through (default: params monitoring.llm.model_card if it exists)")
    return parser


def main(argv=None) -> int:
    from nsh_pipeline.evals.gate import BaselineError
    from nsh_pipeline.evals.models import ModelUnavailable

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    try:
        run_monitoring(load_params(args.params), args.period, args.scenario, args.out_dir, args.model,
                       warehouse_path=args.warehouse, questions_path=args.questions, baseline=args.baseline,
                       questions_log=args.questions_log, model_card=args.model_card)
    except (MonitoringSetupError, ModelUnavailable, BaselineError, TrainingWindowError, ValueError) as err:
        logger.error("%s", err)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
