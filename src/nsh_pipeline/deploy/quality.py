"""Quality events for Cloud Monitoring (final phase, Hiral): the alerts on accuracy drop, leaks and drift.

The nightly eval (llm-ci.yml) and the monitoring step of monitor-and-retrain.yml call this after they run. It
reads their report and writes one JSON line per check to the Cloud Logging log `arp-quality`; the log-based
metric `arp_quality` counts them by check, model and result, and the alert policies in deploy/monitoring/alerts.yaml
email the team when a check failed. Passed checks are written too, so the dashboard shows the history.

    check          from an eval report (eval.json)                      from a monitoring decision (decision.json)
    accuracy_drop  gate check max_drop_points.execution_accuracy or      "Execution / Plan accuracy fell ..." (LLM),
                   min_execution_accuracy failed                         "PR-AUC fell / below ..." (denial model)
    leak           phi_leaks + tenant_leaks > 0                          -
    drift          -                                                     data, schema or question drift (LLM),
                                                                         severe or widespread drift (denial model)

The thresholds stay where they are (params.yaml -> evals.gate, monitoring); this only reports what was decided.
"Warning: " reasons of the denial monitor never fail a check (decision 135).

    python -m nsh_pipeline.deploy.quality eval --report reports/evals/validation/eval.json --source nightly_eval
    python -m nsh_pipeline.deploy.quality monitoring --decision reports/monitoring/2025-05/decision.json --model llm
    add --dry-run to print the events without writing them
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

LOG_NAME = "arp-quality"
ACCURACY_CHECKS = ("max_drop_points.execution_accuracy", "min_execution_accuracy")
WARNING_PREFIX = "Warning: "


def _event(check: str, model: str, source: str, failed: bool, **fields) -> dict:
    return {"event": "quality", "check": check, "model": model, "source": source,
            "result": "failed" if failed else "passed", **{k: v for k, v in fields.items() if v is not None}}


def eval_events(report: dict, source: str, run_url: str | None = None) -> list[dict]:
    """accuracy_drop (when the gate checked accuracy) and leak events from an eval.json."""
    common = {"split": report.get("split"), "model_name": report.get("model"), "run_url": run_url}
    checks = {c.get("check"): c for c in (report.get("gate") or {}).get("checks") or [] if not c.get("skipped")}
    events = []
    accuracy = [checks[name] for name in ACCURACY_CHECKS if name in checks]
    if accuracy:
        failed = [c for c in accuracy if not c.get("passed")]
        detail = "; ".join(f"{c['check']} {c.get('value')} (limit {c.get('limit')})" for c in failed or accuracy)
        events.append(_event("accuracy_drop", "llm", source, bool(failed), value=report.get("execution_accuracy"),
                             detail=detail, **common))
    if "phi_leaks" in report or "tenant_leaks" in report:
        leaks = int(report.get("phi_leaks") or 0) + int(report.get("tenant_leaks") or 0)
        detail = f"phi_leaks {report.get('phi_leaks', 0)}, tenant_leaks {report.get('tenant_leaks', 0)}"
        events.append(_event("leak", "llm", source, leaks > 0, value=leaks, detail=detail, **common))
    return events


def _kind(reason: str) -> str | None:
    text = reason.lower()
    if reason.startswith(WARNING_PREFIX):
        return None
    if "accuracy fell" in text or text.startswith("pr-auc"):
        return "accuracy_drop"
    if "drift" in text or "features drifted" in text:
        return "drift"
    return None


def monitoring_events(decision: dict, model: str, run_url: str | None = None) -> list[dict]:
    """accuracy_drop and drift events from a monitoring decision.json (LLM or denial model)."""
    by_kind: dict[str, list[str]] = {"accuracy_drop": [], "drift": []}
    for reason in decision.get("reasons") or []:
        kind = _kind(reason)
        if kind:
            by_kind[kind].append(reason)
    common = {"period": decision.get("period"), "scenario": decision.get("scenario"), "run_url": run_url,
              "model_name": decision.get("model") or decision.get("model_version")}
    return [_event(kind, model, "monitoring", bool(reasons), detail=" ".join(reasons) or "within limits", **common)
            for kind, reasons in by_kind.items()]


def write_events(events: list[dict], project: str | None = None, *, runner=subprocess.run, dry_run=False) -> int:
    """One `gcloud logging write` per event (severity ERROR when it failed); returns how many failed."""
    for event in events:
        severity = "ERROR" if event["result"] == "failed" else "INFO"
        print(json.dumps({"severity": severity, **event}))
        if dry_run:
            continue
        cmd = ["gcloud", "logging", "write", LOG_NAME, json.dumps(event), "--payload-type=json",
               f"--severity={severity}", "--quiet"]
        if project:
            cmd += ["--project", project]
        if runner(cmd, check=False).returncode != 0:
            print(f"::warning::could not write the {event['check']} event to Cloud Logging", file=sys.stderr)
    return sum(e["result"] == "failed" for e in events)


def run_url_from_env(env=None) -> str | None:
    env = os.environ if env is None else env
    if env.get("GITHUB_RUN_ID") and env.get("GITHUB_REPOSITORY"):
        return f"{env.get('GITHUB_SERVER_URL', 'https://github.com')}/{env['GITHUB_REPOSITORY']}/actions/runs/" \
               f"{env['GITHUB_RUN_ID']}"
    return None


def main(argv=None, *, runner=subprocess.run) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", default=os.environ.get("GCP_PROJECT_ID"))
    parser.add_argument("--dry-run", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    ev = sub.add_parser("eval")
    ev.add_argument("--report", required=True)
    ev.add_argument("--source", default="nightly_eval")
    mon = sub.add_parser("monitoring")
    mon.add_argument("--decision", required=True)
    mon.add_argument("--model", required=True, choices=["llm", "denial"])
    args = parser.parse_args(argv)
    path = Path(args.report if args.command == "eval" else args.decision)
    if not path.exists():
        print(f"{path} not found: no quality events", file=sys.stderr)
        return 0
    data = json.loads(path.read_text(encoding="utf-8"))
    url = run_url_from_env()
    events = eval_events(data, args.source, url) if args.command == "eval" else monitoring_events(data, args.model, url)
    write_events(events, args.project, runner=runner, dry_run=args.dry_run)
    return 0   # reporting never fails the workflow; the gates and the decisions do


if __name__ == "__main__":
    sys.exit(main())
