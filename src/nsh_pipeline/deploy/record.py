"""Deployment record: every deploy attempt -> reports/deploy/deployment.json, history.jsonl and one JSON log line.

    python -m nsh_pipeline.deploy.record --stage build/serve/stage.json --status deployed \
        --image ... --revision arp-api-... --previous-revision arp-api-... --url https://... [--smoke smoke.json]

The printed log line is what the deploy script sends to Cloud Logging (log name arp-deployments). With --alert,
a failed or rolled-back deployment also emails the team (utils.alerts, the same SMTP settings as phase 2).
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from nsh_pipeline.config import load_params

STATUSES = ("deployed", "failed", "rolled_back", "skipped")
ALERT_STATUSES = ("failed", "rolled_back")


def build_record(stage: dict, *, status: str, service: str, region: str, image: str | None = None,
                 revision: str | None = None, previous_revision: str | None = None, url: str | None = None,
                 smoke: dict | None = None, reason: str | None = None, run_url: str | None = None,
                 now: datetime | None = None) -> dict:
    """reports/deploy/deployment.json contract (task assigner 2.5) plus what is needed to audit or roll back."""
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}, got {status!r}")
    if reason is None and smoke and not smoke.get("passed"):
        reason = "; ".join(smoke.get("reasons") or []) or "smoke test failed"
    return {
        "status": status,
        "model_version": stage.get("model_version"),
        "model_name": stage.get("model_name"),
        "threshold": stage.get("threshold"),
        "data_version": stage.get("data_version"),
        "git_sha": stage.get("git_sha"),
        "image": image,
        "service": service,
        "region": region,
        "revision": revision,
        "previous_revision": previous_revision,
        "url": url,
        "smoke_test": {"passed": smoke.get("passed"), "checks": smoke.get("checks"),
                       "predict_latency_ms": smoke.get("predict_latency_ms")} if smoke else None,
        "reason": reason,
        "run_url": run_url,
        "deployed_at": (now or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
    }


def write_record(record: dict, out_dir) -> Path:
    """deployment.json = the latest attempt; history.jsonl = every attempt, one line each."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "deployment.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    with (out / "history.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return path


def log_line(record: dict) -> str:
    """One JSON line for Cloud Logging: severity ERROR for failed / rolled-back, so log-based alerts can match it."""
    severity = "ERROR" if record["status"] in ALERT_STATUSES else "INFO"
    return json.dumps({"event": "deployment", "severity": severity, **record})


def alert(record: dict, env: dict | None = None) -> list[str]:
    from nsh_pipeline.utils.alerts import send_alert

    title = f"[arp-api] deployment {record['status']}: {record['model_version']}"
    previous = record.get("previous_revision") or "the previous revision"
    body = (f"Deployment of model {record['model_version']} to Cloud Run service {record['service']} "
            f"{record['status'].replace('_', ' ')}. Traffic stays on {previous}."
            f"\nReason: {record.get('reason')}\nRun: {record.get('run_url')}")
    return send_alert(title, body, details=record, env=env)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Record a deployment attempt.")
    parser.add_argument("--stage", default="build/serve/stage.json")
    parser.add_argument("--status", required=True, choices=STATUSES)
    parser.add_argument("--image")
    parser.add_argument("--revision")
    parser.add_argument("--previous-revision")
    parser.add_argument("--url")
    parser.add_argument("--smoke", help="smoke.json from nsh_pipeline.deploy.smoke")
    parser.add_argument("--reason")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--alert", action="store_true", help="email the team when the status is failed / rolled_back")
    args = parser.parse_args(argv)

    deploy = load_params(args.params)["deploy"]
    stage = json.loads(Path(args.stage).read_text(encoding="utf-8"))
    smoke = None
    if args.smoke and Path(args.smoke).exists():
        smoke = json.loads(Path(args.smoke).read_text(encoding="utf-8"))
    env, run_url = os.environ, None
    if env.get("GITHUB_RUN_ID"):
        run_url = f"{env.get('GITHUB_SERVER_URL')}/{env.get('GITHUB_REPOSITORY')}/actions/runs/{env['GITHUB_RUN_ID']}"
    record = build_record(stage, status=args.status, service=deploy["service"], region=deploy["region"],
                          image=args.image, revision=args.revision, previous_revision=args.previous_revision,
                          url=args.url, smoke=smoke, reason=args.reason, run_url=run_url)
    write_record(record, Path(deploy["record_file"]).parent)
    if args.alert and record["status"] in ALERT_STATUSES:
        alert(record)
    print(log_line(record))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
