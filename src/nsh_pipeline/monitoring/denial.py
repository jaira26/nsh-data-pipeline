"""Denial-model monitoring for one month -> reports/monitoring/denial/<period>/decision.json.

    python -m nsh_pipeline.monitoring.denial --period 2025-05
    python -m nsh_pipeline.monitoring.denial --period 2025-05 --scenario late_labels \
        --out-dir reports/monitoring/scenarios/late_labels/denial

The month's features (modeling.dataset.FEATURE_COLUMNS) against the training split: PSI and Kolmogorov-Smirnov for
numeric features, chi-square and Jensen-Shannon for categorical ones, plus an Evidently report. PR-AUC, recall,
precision and F1 only on labels with label_available_date <= the month's as-of date; fewer than
monitoring.denial.min_labels -> a drift-only decision. Read by Kalpan's retraining.run.

CHECKPOINT A: interface stub. It writes a decision.json with every field present, retrain false and status "stub".
Checkpoint E fills in the checks.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from nsh_pipeline.config import load_params
from nsh_pipeline.monitoring.run import monitoring_settings, scenario_names
from nsh_pipeline.monitoring.schema import check_period, empty_denial_decision
from nsh_pipeline.validation.common import write_json

logger = logging.getLogger(__name__)


def denial_settings(params: dict) -> dict:
    settings = monitoring_settings(params).get("denial")
    if not settings:
        raise ValueError("params.yaml has no 'monitoring.denial' section")
    return settings


def run_denial_monitoring(params: dict, period: str, scenario: str | None = None, out_dir=None,
                          model_version: str | None = None) -> dict:
    settings = denial_settings(params)
    scenario = scenario or params["stream"]["scenario"]
    if scenario not in scenario_names(params):
        raise ValueError(f"unknown scenario {scenario!r}; expected one of {scenario_names(params)}")
    decision = empty_denial_decision(check_period(period), model_version, scenario)
    path = Path(out_dir or settings["out_dir"]) / period / "decision.json"
    write_json(decision, path)
    logger.info("Wrote %s (stub)", path)
    return decision


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Denial-model monitoring for one month -> decision.json")
    parser.add_argument("--period", required=True, help="YYYY-MM")
    parser.add_argument("--scenario", default=None, help="default: params stream.scenario")
    parser.add_argument("--model-version", default=None, help="default: the registry's production version")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--out-dir", default=None, help="default: params monitoring.denial.out_dir")
    return parser


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    run_denial_monitoring(load_params(args.params), args.period, args.scenario, args.out_dir, args.model_version)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
