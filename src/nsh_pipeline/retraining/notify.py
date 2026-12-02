"""Retraining and deployment notifications (guidelines §5.5), sent with the existing email / Slack alerts.

    triggered   retraining started, with the monitoring reasons and the data window
    deferred    retraining was needed but a guard (cooldown, weekly limit, too few labels) held it back
    promoted    the retrained model beat production and was pushed; redeploy started
    deployed    the new model is live (sent by the loop when the deploy run succeeds, or by the deploy
                workflow itself:  python -m nsh_pipeline.retraining.notify --event deployed)
    kept        a gate blocked the retrained model or it was not better: production stays
    failed      a step crashed (monitoring, window, pipeline or deploy)
    skipped     no retrain needed (logged only unless retraining.notify_on_skip)

Titles start with "NSH retraining" / "NSH deployment" so they are easy to filter in a mailbox.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

from nsh_pipeline.registry.promote import ci_run_url
from nsh_pipeline.utils.alerts import send_alert

EVENTS = ("triggered", "deferred", "promoted", "deployed", "kept", "failed", "skipped")


def message(event: str, report: dict) -> tuple[str, str]:
    """(title, body) for one outcome. `report` is the loop's retrain.json (any missing key is fine)."""
    if event not in EVENTS:
        raise ValueError(f"Unknown event {event!r}; expected one of {EVENTS}")
    period = report.get("period", "?")
    trigger = report.get("trigger") or {}
    reasons = trigger.get("reasons") or []
    registry = report.get("registry") or {}
    deploy = report.get("deploy") or {}
    window = report.get("window_label")
    production = report.get("production_version_before") or trigger.get("model_version")
    lines = [f"Period: {period}", f"Production model before: {production or 'none'}"]
    if reasons:
        lines.append("Monitoring reasons:\n" + "\n".join(f"  - {r}" for r in reasons))
    if window:
        lines.append(f"Data window: {window}")

    if event == "triggered":
        title = f"NSH retraining triggered for {period}"
    elif event == "deferred":
        title = f"NSH retraining deferred for {period} ({trigger.get('guard')})"
        lines.append(f"Guard: {trigger.get('detail')}")
    elif event == "skipped":
        title = f"NSH retraining not needed for {period}"
        lines.append(trigger.get("detail") or "monitoring: no retrain")
    elif event == "promoted":
        title = f"NSH retraining promoted {registry.get('version')}"
        lines += [f"Registry: {registry.get('reason')}", f"Redeploy: {deploy.get('status', 'not started')}"]
    elif event == "deployed":
        version = deploy.get("model_version") or registry.get("version")
        title = f"NSH deployment: {version} is live"
        lines += [f"Deploy: {deploy.get('status')}", f"Service: {deploy.get('url') or 'n/a'}",
                  f"Revision: {deploy.get('revision') or 'n/a'}"]
    elif event == "kept":
        title = f"NSH retraining kept production {registry.get('production_version') or production}"
        lines.append(f"Decision: {registry.get('reason') or report.get('detail')}")
    else:
        title = f"NSH retraining failed for {period}"
        lines.append(f"Error: {report.get('error') or report.get('detail') or 'see the CI log'}")

    if deploy.get("run_url"):
        lines.append(f"Deploy run: {deploy['run_url']}")
    if report.get("mlflow_run_id"):
        lines.append(f"MLflow run: {report['mlflow_run_id']}")
    if report.get("ci_run"):
        lines.append(f"Run: {report['ci_run']}")
    return title, "\n".join(lines)


def notify(event: str, report: dict, *, alert=None, env: dict | None = None) -> list[str]:
    title, body = message(event, report)
    return (alert or send_alert)(title, body, env=env)


def deployed_report(deployment: dict, env=None) -> dict:
    """retrain-style report from reports/deploy/deployment.json (Hiral, §2.5) for the 'deployed' mail."""
    return {"period": deployment.get("period", "n/a"), "deploy": {**deployment, "status": deployment.get("status")},
            "registry": {"version": deployment.get("model_version")}, "ci_run": ci_run_url(env)}


def main(argv=None) -> list[str]:
    parser = argparse.ArgumentParser(description="Send a retraining / deployment notification.")
    parser.add_argument("--event", choices=EVENTS, required=True)
    parser.add_argument("--report", default="reports/retraining/latest.json", help="the loop's retrain.json")
    parser.add_argument("--deployment", default="reports/deploy/deployment.json", help="for --event deployed")
    parser.add_argument("--error", default=None, help="for --event failed")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.event == "deployed" and Path(args.deployment).exists():
        report = deployed_report(json.loads(Path(args.deployment).read_text(encoding="utf-8")), os.environ)
    elif Path(args.report).exists():
        report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    else:
        report = {"ci_run": ci_run_url(os.environ)}
    if args.error:
        report["error"] = args.error
    return notify(args.event, report)


if __name__ == "__main__":  # pragma: no cover
    main()
