"""The monitor -> retrain -> validate -> promote-if-better -> redeploy loop (task assigner §2.6, guidelines §5.3-5.5).

    python -m nsh_pipeline.retraining.run --period latest            # what the daily workflow runs
    python -m nsh_pipeline.retraining.run --period 2025-09 --force   # ignore cooldown / weekly limit / labels
    python -m nsh_pipeline.retraining.run --dry-run                   # decide only, train nothing

  1. period: --period, or the newest folder in data/stream/
  2. monitoring: retraining.monitor_cmd (Raj's monitoring.run) -> reports/monitoring/<period>/decision.json
  3. trigger: retrain / skip / defer with the guards in trigger.py (cooldown, weekly limit, labels, done)
  4. retrain: build the latest data window (Jairaghavendra's build_latest_window) into retraining.window_dir,
     then run retraining.pipeline on it: train -> validation gate -> bias gate -> registry decision.
     These are the same phase-2 commands as `dvc repro register`, only pointed at the new window.
  5. promoted -> start the deploy workflow and wait for it; kept (gate blocked or not better) -> production stays
  6. notify every outcome; write reports/retraining/<period>/retrain.json (+ latest.json) and the history;
     log an MLflow run (stage=retraining) tagged with the trigger reasons and the data window. The training,
     validation and bias runs of the retrain carry the same tags (NSH_RUN_TAGS).

Exit code 1 only when a step crashed (outcome "failed"); skip, defer and kept are valid results.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shlex
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from nsh_pipeline.config import load_params
from nsh_pipeline.modeling.tracking import RUN_TAGS_ENV
from nsh_pipeline.registry.decide import registry_settings
from nsh_pipeline.registry.notify import classify_failure
from nsh_pipeline.registry.promote import ci_run_url, read_json, write_json
from nsh_pipeline.retraining import notify as notifications
from nsh_pipeline.retraining.dispatch import dispatch_deploy, github_request, wait_for_deploy
from nsh_pipeline.retraining.trigger import (
    DEFER, RETRAIN, RETRAIN_STARTED, SKIP, append_history, evaluate_trigger, read_decision, read_history,
    retraining_settings,
)
from nsh_pipeline.retraining.window import build_window, count_labels, resolve_period, window_label, window_summary
from nsh_pipeline.utils.alerts import send_alert

logger = logging.getLogger(__name__)

# The phase-2 model pipeline (dvc.yaml: train -> validate_model -> model_bias -> register) on the window.
# The sensitivity stage is left out: it gates nothing and the registry bundle does not include it.
DEFAULT_PIPELINE = [
    "python -m nsh_pipeline.modeling.train --data-dir {data_dir} --params {params} --n-trials {n_trials}",
    "python -m nsh_pipeline.modeling.evaluate --params {params} --model-dir models/best --data-dir {data_dir} "
    "--out-dir {reports_dir}",
    "python -m nsh_pipeline.modeling.fairness --params {params} --data-dir {data_dir} --models-dir models "
    "--out-dir {reports_dir}",
    "python -m nsh_pipeline.registry.promote --params {params} --reports-dir {reports_dir} --data-dir {data_dir} "
    "--no-alerts",
]

SKIPPED, DEFERRED, DRY_RUN = "skipped", "deferred", "dry_run"
PROMOTED, DEPLOYED, KEPT, FAILED = "promoted", "deployed", "kept", "failed"


class StepFailed(RuntimeError):
    def __init__(self, step: str, code: int):
        super().__init__(f"{step} exited with code {code}")
        self.step, self.code = step, code


def run_command(command: str, env: dict) -> int:
    """Run one step; a leading `python` is this interpreter, so steps use the loop's environment."""
    logger.info("$ %s", command)
    args = shlex.split(command)
    if args and args[0] in ("python", "python3"):
        args[0] = sys.executable
    return subprocess.run(args, env=env, check=False).returncode


def step_name(command: str) -> str:
    """'python -m nsh_pipeline.modeling.train ...' -> 'train'."""
    parts = shlex.split(command)
    return parts[parts.index("-m") + 1].rsplit(".", 1)[-1] if "-m" in parts else parts[0]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def run_loop(params: dict, params_path="params.yaml", *, period: str = "latest", force: bool = False,
             dry_run: bool = False, skip_monitoring: bool = False, n_trials: int | None = None,
             wait_deploy: bool = True, env: dict | None = None, runner=run_command, builder=None,
             alert=send_alert, request=github_request, now: datetime | None = None, sleep=time.sleep) -> dict:
    """Run the loop once; return the report that is also written to reports/retraining/<period>/retrain.json."""
    settings = retraining_settings(params)
    env = dict(os.environ if env is None else env)
    now = now or utc_now()
    history_file = settings["history_file"]
    report = {"retrain_id": uuid.uuid4().hex[:12], "started_at": now.isoformat(), "period": period,
              "outcome": None, "dry_run": dry_run, "forced": force, "ci_run": ci_run_url(env), "steps": []}

    def send(event: str) -> None:
        report.setdefault("notifications", []).append(
            {"event": event, "channels": notifications.notify(event, report, alert=alert, env=env)})

    try:
        report["period"] = period = resolve_period(period, settings["stream_dir"])
        values = {"period": period, "params": str(params_path), "data_dir": str(settings["window_dir"]),
                  "reports_dir": str(settings["reports_dir"]),
                  "n_trials": n_trials or (params.get("model") or {}).get("n_trials", 25)}
        if not skip_monitoring:
            _run(settings["monitor_cmd"].format(**values), env, runner, report, name="monitoring")
        decision = read_decision(period, settings["monitoring_dir"])
        trigger = evaluate_trigger(decision, read_history(history_file), settings, now=now, force=force,
                                   label_count=count_labels(period, settings["stream_dir"]))
        report["trigger"] = trigger.to_dict()
        report["production_version_before"] = _production_version(params) or trigger.model_version
        logger.info("Trigger for %s: %s (%s)", period, trigger.action, trigger.detail)

        if trigger.action == SKIP:
            report["outcome"] = SKIPPED
            if settings["notify_on_skip"]:
                send("skipped")
        elif trigger.action == DEFER:
            report["outcome"] = DEFERRED
            send("deferred")
        elif dry_run:
            report["outcome"] = DRY_RUN
        else:
            assert trigger.action == RETRAIN
            _retrain(params, settings, values, trigger, report, env, runner, builder, send, request,
                     wait_deploy, sleep)
    except Exception as exc:
        logger.exception("Retraining loop failed")
        report["outcome"], report["error"] = FAILED, f"{type(exc).__name__}: {exc}"
        send("failed")
    finally:
        report["finished_at"] = utc_now().isoformat()
        _write(report, settings, history_file)
    return report


def _retrain(params, settings, values, trigger, report, env, runner, builder, send, request, wait_deploy, sleep):
    # Recorded before training starts, so a crashing retrain still counts for the cooldown and weekly limit.
    append_history(settings["history_file"], {"at": report["started_at"], "action": RETRAIN_STARTED,
                                              "period": trigger.period, "model_version": trigger.model_version,
                                              "retrain_id": report["retrain_id"], "reasons": trigger.reasons})
    data_dir = build_window(trigger.period, settings["window_dir"], params=params,
                            stream_dir=settings["stream_dir"], builder=builder)
    report["window"] = window_summary(data_dir, trigger.period)
    report["window_label"] = window_label(report["window"])
    send("triggered")

    reports_dir = Path(settings["reports_dir"])
    decision_file = Path(registry_settings(params)["decision_file"])
    for stale in (reports_dir / "validation.json", reports_dir / "bias.json", decision_file):
        stale.unlink(missing_ok=True)   # so a blocked gate is never confused with an older run's report

    tags = {"trigger": "forced" if report["forced"] else "monitoring", "retrain_id": report["retrain_id"],
            "retrain_period": trigger.period, "trigger_reasons": "; ".join(trigger.reasons)[:4000],
            "data_window": report["window_label"]}
    step_env = {**env, RUN_TAGS_ENV: json.dumps(tags)}
    try:
        for command in settings["pipeline"] or DEFAULT_PIPELINE:
            _run(command.format(**values), step_env, runner, report)
    except StepFailed as exc:
        title, body = classify_failure(reports_dir)
        if "blocked" in title:          # validation or bias gate said no: production stays, as required
            report["outcome"], report["registry"] = KEPT, {"reason": body, "production_version":
                                                           report["production_version_before"]}
            send("kept")
            _log_mlflow(params, report, tags)
            return
        raise RuntimeError(f"model pipeline step {exc.step} failed (exit {exc.code})") from exc

    registry = read_json(decision_file) or {}
    report["registry"] = {k: registry.get(k) for k in ("promoted", "version", "production_version", "reason",
                                                       "backend")}
    if not registry.get("promoted"):
        report["outcome"] = KEPT
        send("kept")
    else:
        report["outcome"] = PROMOTED
        report["deploy"] = _redeploy(settings, registry, env, request, wait_deploy, sleep)
        send("promoted")
        if report["deploy"]["status"] == "succeeded":
            report["outcome"] = DEPLOYED
            send("deployed")
        elif report["deploy"]["status"] in ("dispatch_failed", "deploy_failed", "timed_out"):
            report["error"] = f"redeploy {report['deploy']['status']}: {report['deploy'].get('detail')}"
            send("failed")
    _log_mlflow(params, report, tags)


def _redeploy(settings, registry, env, request, wait_deploy, sleep) -> dict:
    if registry.get("backend") != "gcp":
        return {"status": "not_started", "detail": "local test registry: production on Cloud Run is unchanged"}
    inputs = {k: str(v).format(version=registry.get("version")) for k, v in (settings["deploy_inputs"] or {}).items()}
    started = dispatch_deploy(env, settings["deploy_workflow"], inputs, request=request)
    if wait_deploy:
        started = wait_for_deploy(env, started, timeout_minutes=float(settings["deploy_wait_minutes"]),
                                  request=request, sleep=sleep)
    return started


def _run(command: str, env: dict, runner, report: dict, name: str | None = None) -> None:
    name = name or step_name(command)
    start = time.monotonic()
    code = runner(command, env)
    report["steps"].append({"step": name, "exit_code": code, "seconds": round(time.monotonic() - start, 1)})
    if code != 0:
        raise StepFailed(name, code)


def _production_version(params: dict) -> str | None:
    record = read_json(registry_settings(params)["production_file"])
    return (record or {}).get("version")


def _log_mlflow(params: dict, report: dict, tags: dict) -> None:
    """One MLflow run per retrain (stage=retraining); never fails the loop."""
    if not retraining_settings(params)["log_mlflow"]:
        return
    try:
        import mlflow

        from nsh_pipeline.modeling.tracking import git_sha, setup_mlflow
        setup_mlflow((params.get("model") or {}).get("mlflow"))
        with mlflow.start_run(run_name=f"retrain-{report['period']}") as run:
            mlflow.set_tags({**tags, "stage": "retraining", "outcome": report["outcome"], "git_sha": git_sha(),
                             "data_version": (report.get("window") or {}).get("data_version") or "unknown",
                             "production_before": str(report.get("production_version_before")),
                             "new_version": str((report.get("registry") or {}).get("version"))})
            mlflow.log_params({"period": report["period"], "forced": report["forced"],
                               "window_from": report["window"]["from"], "window_to": report["window"]["to"]})
            for split, info in report["window"]["splits"].items():
                mlflow.log_metrics({f"{split}_rows": info["rows"], f"{split}_denial_rate": info["denial_rate"]})
            mlflow.log_dict(report.get("trigger") or {}, "retraining/trigger.json")
            report["mlflow_run_id"] = run.info.run_id
    except Exception as exc:
        logger.warning("Could not log the retrain to MLflow (%s: %s)", type(exc).__name__, exc)


def _write(report: dict, settings: dict, history_file) -> None:
    out = Path(settings["out_dir"])
    write_json(report, out / str(report["period"]) / "retrain.json")
    write_json(report, out / "latest.json")
    trigger = report.get("trigger") or {}
    append_history(history_file, {"at": report["finished_at"], "action": "outcome", "outcome": report["outcome"],
                                  "period": report["period"], "model_version": trigger.get("model_version"),
                                  "guard": trigger.get("guard"), "retrain_id": report["retrain_id"],
                                  "new_version": (report.get("registry") or {}).get("version")})


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description="Monitor -> retrain -> promote-if-better -> redeploy, once.")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--period", default="latest", help="YYYY-MM or 'latest' (newest folder in data/stream)")
    parser.add_argument("--force", action="store_true", help="skip cooldown, weekly limit and label guards")
    parser.add_argument("--dry-run", action="store_true", help="decide only; train and deploy nothing")
    parser.add_argument("--skip-monitoring", action="store_true", help="use the existing decision.json")
    parser.add_argument("--n-trials", type=int, default=None, help="Optuna trials per model (CI uses few)")
    parser.add_argument("--no-wait", action="store_true", help="start the deploy workflow but do not wait for it")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    report = run_loop(load_params(args.params), args.params, period=args.period, force=args.force,
                      dry_run=args.dry_run, skip_monitoring=args.skip_monitoring, n_trials=args.n_trials,
                      wait_deploy=not args.no_wait)
    print(json.dumps({k: report.get(k) for k in ("period", "outcome", "trigger", "registry", "deploy")},
                     indent=2, default=str))
    if report["outcome"] == FAILED:
        raise SystemExit(1)
    return report


if __name__ == "__main__":  # pragma: no cover
    main()
