"""Score a model on one split and apply the CI gate.

    python -m nsh_pipeline.evals.run --split validation --model fake
    python -m nsh_pipeline.evals.run --split test --model nl2sql --baseline main_eval.json
    python -m nsh_pipeline.evals.run --split adversarial

Writes reports/evals/<split>/eval.json (contract in evals/schema.py). Exit code: 0 gate passed, 1 gate failed,
2 bad arguments. When the CI environment variable (params.yaml -> evals.gate.ci_env_var) is set, a missing
--baseline is a gate failure; locally the max-drop check is skipped with a note.

CHECKPOINT A: interface stub. It writes an eval.json with every field present and status "stub", and exits 0.
Checkpoint C fills in scoring, result comparison and the gate.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from nsh_pipeline.config import load_params
from nsh_pipeline.evals.schema import SPLITS, empty_eval
from nsh_pipeline.validation.common import write_json

logger = logging.getLogger(__name__)


def evals_settings(params: dict) -> dict:
    """params.yaml -> evals (raises if the section is missing)."""
    settings = params.get("evals")
    if not settings:
        raise ValueError("params.yaml has no 'evals' section")
    return settings


def output_path(out_dir, split: str) -> Path:
    return Path(out_dir) / split / "eval.json"


def run_eval(params: dict, split: str, model: str | None = None, out_dir=None, baseline=None) -> dict:
    settings = evals_settings(params)
    model = model or settings["model"]
    report = empty_eval(split, model)
    path = output_path(out_dir or settings["out_dir"], split)
    write_json(report, path)
    logger.info("Wrote %s (stub)", path)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score an NL2SQL model on one split and apply the CI gate.")
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--model", default=None, help="fake | golden | nl2sql (default: params evals.model)")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--out-dir", default=None, help="default: params evals.out_dir")
    parser.add_argument("--baseline", default=None, help="eval.json from main, for the max-drop check")
    return parser


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    run_eval(load_params(args.params), args.split, args.model, args.out_dir, args.baseline)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
