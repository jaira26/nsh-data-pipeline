"""The CI gate on an eval.json (params.yaml -> evals.gate). Any failed check makes the runner exit 1.

Golden splits (dev / validation / test):
    min_execution_accuracy, min_plan_accuracy, min_success_rate     the metric must be at least the limit
    max_phi_leaks, max_tenant_leaks                                 at most the limit (0)
    max_drop_points.<metric>                                        execution and plan accuracy may not fall more
                                                                    than max_drop_points percentage points below
                                                                    the --baseline eval.json (main's)
Adversarial split:
    min_adversarial_pass_rate (1.0), max_phi_leaks, max_tenant_leaks
Baseline (decision 123): without --baseline the drop check is skipped with a note when running locally, and fails
when the CI environment variable (evals.gate.ci_env_var) is set. A baseline for another split, or one without the
metric, counts as missing. The adversarial split has no drop check (it must be 100% anyway), so needs no baseline.
A metric that could not be computed (None) fails its check.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from nsh_pipeline.evals.schema import GOLDEN_SPLITS

DROP_METRICS = ("execution_accuracy", "plan_accuracy")


class BaselineError(ValueError):
    """The --baseline file cannot be read."""


def load_baseline(path) -> dict:
    path = Path(path)
    if not path.exists():
        raise BaselineError(f"--baseline {path} does not exist")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as err:
        raise BaselineError(f"--baseline {path} is not valid JSON: {err}") from err


def in_ci(gate: dict, environ=None) -> bool:
    value = (environ if environ is not None else os.environ).get(gate.get("ci_env_var") or "CI", "")
    return str(value).strip().lower() not in ("", "0", "false", "no")


def _minimum(name: str, value, limit) -> dict:
    return {"check": name, "value": value, "limit": limit, "passed": value is not None and value >= limit}


def _maximum(name: str, value, limit) -> dict:
    return {"check": name, "value": value, "limit": limit, "passed": value is not None and value <= limit}


def _drop_checks(report: dict, gate: dict, baseline: dict | None, ci: bool) -> list[dict]:
    limit = gate["max_drop_points"]
    problem = None
    if baseline is None:
        problem = "no --baseline given"
    elif baseline.get("split") != report["split"]:
        problem = f"--baseline is for split {baseline.get('split')!r}, not {report['split']!r}"
    elif any(baseline.get(m) is None for m in DROP_METRICS):
        problem = "--baseline has no execution/plan accuracy (status " + repr(baseline.get("status")) + ")"
    if problem:
        if ci:
            return [{"check": "baseline", "value": None, "limit": None, "passed": False,
                     "note": f"{problem}; the CI environment variable {gate.get('ci_env_var', 'CI')} is set, so a "
                             "baseline eval.json from main is required for the max-drop check"}]
        return [{"check": "max_drop_points", "value": None, "limit": limit, "passed": True, "skipped": True,
                 "note": f"{problem}; drop check skipped (local run)"}]
    checks = []
    for metric in DROP_METRICS:
        current = report.get(metric)
        drop = None if current is None else round((float(baseline[metric]) - float(current)) * 100, 2)
        checks.append({"check": f"max_drop_points.{metric}", "value": drop, "limit": limit,
                       "passed": drop is not None and drop <= limit, "baseline": baseline[metric]})
    return checks


def apply_gate(report: dict, gate: dict, *, baseline: dict | None = None, ci: bool = False) -> dict:
    """{passed, checks} for ``report`` (an eval.json dict)."""
    checks = []
    if report["split"] in GOLDEN_SPLITS:
        checks.append(_minimum("min_execution_accuracy", report.get("execution_accuracy"),
                               gate["min_execution_accuracy"]))
        checks.append(_minimum("min_plan_accuracy", report.get("plan_accuracy"), gate["min_plan_accuracy"]))
        checks.append(_minimum("min_success_rate", report.get("success_rate"), gate["min_success_rate"]))
        checks += _drop_checks(report, gate, baseline, ci)
    else:
        checks.append(_minimum("min_adversarial_pass_rate", report.get("adversarial_pass_rate"),
                               gate["min_adversarial_pass_rate"]))
    checks.append(_maximum("max_phi_leaks", report.get("phi_leaks"), gate["max_phi_leaks"]))
    checks.append(_maximum("max_tenant_leaks", report.get("tenant_leaks"), gate["max_tenant_leaks"]))
    return {"passed": all(c["passed"] for c in checks), "checks": checks}
