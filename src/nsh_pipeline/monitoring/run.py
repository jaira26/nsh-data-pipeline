"""LLM monitoring for one month -> reports/monitoring/<period>/decision.json.

    python -m nsh_pipeline.monitoring.run --period 2025-05
    python -m nsh_pipeline.monitoring.run --period 2025-05 --scenario schema_change \
        --out-dir reports/monitoring/scenarios/schema_change

Checks (task assigner 1.4): accuracy and plan accuracy on the month's golden questions vs the baseline (decay),
an Evidently data-drift report, schema drift against the semantic layer, and question drift. Thresholds:
params.yaml -> monitoring.llm; scenarios: params.yaml -> stream.scenarios.

CHECKPOINT A: interface stub. It writes a decision.json with every field present, retrain false and status "stub".
Checkpoint D fills in the checks.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from nsh_pipeline.config import load_params
from nsh_pipeline.monitoring.schema import check_period, empty_llm_decision
from nsh_pipeline.validation.common import write_json

logger = logging.getLogger(__name__)


def monitoring_settings(params: dict) -> dict:
    """params.yaml -> monitoring (raises if the section is missing)."""
    settings = params.get("monitoring")
    if not settings:
        raise ValueError("params.yaml has no 'monitoring' section")
    return settings


def scenario_names(params: dict) -> list[str]:
    return list((params.get("stream") or {}).get("scenarios") or {})


def run_monitoring(params: dict, period: str, scenario: str | None = None, out_dir=None, model: str | None = None):
    settings = monitoring_settings(params)
    scenario = scenario or params["stream"]["scenario"]
    if scenario not in scenario_names(params):
        raise ValueError(f"unknown scenario {scenario!r}; expected one of {scenario_names(params)}")
    decision = empty_llm_decision(check_period(period), model or params["evals"]["model"], scenario)
    path = Path(out_dir or settings["out_dir"]) / period / "decision.json"
    write_json(decision, path)
    logger.info("Wrote %s (stub)", path)
    return decision


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LLM monitoring for one month -> decision.json")
    parser.add_argument("--period", required=True, help="YYYY-MM")
    parser.add_argument("--scenario", default=None, help="default: params stream.scenario")
    parser.add_argument("--model", default=None)
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--out-dir", default=None, help="default: params monitoring.out_dir")
    return parser


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    run_monitoring(load_params(args.params), args.period, args.scenario, args.out_dir, args.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
