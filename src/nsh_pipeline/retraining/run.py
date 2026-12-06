"""Retrain the denial model when monitoring says so, and tell people what happened.

    python -m nsh_pipeline.retraining.run --period 2025-06 --params params.yaml
    python -m nsh_pipeline.retraining.run --period 2025-06 --force          # manual run: ignore the decision
    python -m nsh_pipeline.retraining.run --period 2025-06 --dry-run        # print the plan, run nothing

1. decision  reports/monitoring/denial/<period>/decision.json (Raj's monitoring: drift + performance decay).
             No decision file, or retrain=false -> "skipped" (unless --force).
2. guards    cooldown since the last retrain, at most N retrains in 7 days, enough labelled rows in the
             latest window -> "deferred" when one blocks (never with --force for the cooldown/limit).
3. pipeline  the phase-2 pipeline on the latest window, unchanged:
                 stream.window --through <period>  ->  modeling.train  ->  modeling.evaluate (validation gate)
                 ->  modeling.fairness (bias gate)  ->  registry.promote (better than production?)
             then scoring.run re-scores swipe_risk when a new model was promoted.
4. outcome   deployed (promoted) | kept (a gate failed, or not better than production) | deferred | skipped
             | failed (a step crashed); written to reports/retraining/<period>/retrain.json, appended to
             reports/retraining/history.jsonl, and sent as an alert (Slack / email from .env) for
             triggered, deployed, kept, deferred and failed.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from nsh_pipeline.config import load_params
from nsh_pipeline.utils.alerts import send_alert

logger = logging.getLogger(__name__)
PY = sys.executable
DEFAULTS = {"decision_dir": "reports/monitoring/denial", "out_dir": "reports/retraining", "cooldown_days": 7,
            "max_per_week": 2, "min_labelled_rows": 500, "training_dir": "data/training",
            "reports_dir": "reports/model", "notify": True}
GATE_STEPS = {"validate_model", "model_bias"}   # exit 1 = the candidate failed a gate (a decision, not a crash)


def retraining_settings(params: dict) -> dict:
    return {**DEFAULTS, **(params.get("retraining") or {})}


def read_json(path) -> dict | None:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def history(out_dir) -> list[dict]:
    path = Path(out_dir) / "history.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def guard_reasons(settings: dict, past: list[dict], now: datetime) -> list[str]:
    """Cooldown and weekly limit, counted over retrains that actually ran."""
    ran = [datetime.fromisoformat(h["at"]) for h in past if h.get("outcome") in ("deployed", "kept")]
    reasons = []
    if ran and now - max(ran) < timedelta(days=settings["cooldown_days"]):
        reasons.append(f"cooldown: last retrain {max(ran).date()} is within {settings['cooldown_days']} days")
    if sum(now - t < timedelta(days=7) for t in ran) >= settings["max_per_week"]:
        reasons.append(f"weekly limit: {settings['max_per_week']} retrains in the last 7 days")
    return reasons


def module_exists(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def plan(period: str, settings: dict, params_path: str) -> list[dict]:
    p, data, reports = ["--params", params_path], settings["training_dir"], settings["reports_dir"]
    steps = [
        {"step": "window", "cmd": [PY, "-m", "nsh_pipeline.stream.window", "--through", period, *p,
                                   "--out-dir", data]},
        {"step": "train", "cmd": [PY, "-m", "nsh_pipeline.modeling.train", "--data-dir", data, *p]},
        {"step": "validate_model", "cmd": [PY, "-m", "nsh_pipeline.modeling.evaluate", *p, "--model-dir",
                                           "models/best", "--data-dir", data, "--out-dir", reports]},
        {"step": "model_bias", "cmd": [PY, "-m", "nsh_pipeline.modeling.fairness", *p, "--data-dir", data,
                                       "--models-dir", "models", "--out-dir", reports]},
        {"step": "register", "cmd": [PY, "-m", "nsh_pipeline.registry.promote", *p, "--reports-dir", reports,
                                     "--data-dir", data, "--no-alerts"]},
    ]
    if module_exists("nsh_pipeline.scoring.run"):   # swipe_risk scoring (its own PR); skipped until merged
        steps.append({"step": "scoring", "cmd": [PY, "-m", "nsh_pipeline.scoring.run", *p], "after_promotion": True})
    return steps


def labelled_rows(training_dir) -> int | None:
    card = read_json(Path(training_dir) / "dataset_card.json")
    return None if card is None else int(card.get("splits", {}).get("train", {}).get("rows", 0))


def run(params: dict, period: str, *, force: bool = False, dry_run: bool = False, params_path: str = "params.yaml",
        runner=subprocess.run, alert=None, now: datetime | None = None) -> dict:
    settings = retraining_settings(params)
    alert = send_alert if alert is None else alert
    now = now or datetime.now(timezone.utc)
    out_dir = Path(settings["out_dir"])
    decision = read_json(Path(settings["decision_dir"]) / period / "decision.json")
    report = {"period": period, "at": now.isoformat(), "forced": force, "decision": decision, "steps": [],
              "outcome": None, "reasons": []}
    steps = plan(period, settings, params_path)

    if not force and not (decision and decision.get("retrain")):
        report.update(outcome="skipped", reasons=["no monitoring decision for this period" if decision is None
                                                  else "monitoring did not ask for a retrain"])
        return _finish(report, settings, alert, notify=False)
    blocked = [] if force else guard_reasons(settings, history(out_dir), now)
    if blocked:
        report.update(outcome="deferred", reasons=blocked)
        return _finish(report, settings, alert)
    if dry_run:
        report.update(outcome="planned", steps=[{"step": s["step"], "cmd": " ".join(s["cmd"])} for s in steps])
        return report
    triggers = (decision or {}).get("reasons") or (["manual run (--force)"] if force else [])
    _notify(alert, settings, f"Denial model retraining triggered ({period})", report | {"reasons": triggers})

    promoted = False
    for step in steps:
        if step.get("after_promotion") and not promoted:
            report["steps"].append({"step": step["step"], "skipped": "no new model promoted"})
            continue
        started = time.perf_counter()
        code = runner(step["cmd"], check=False).returncode
        report["steps"].append({"step": step["step"], "returncode": code,
                                "seconds": round(time.perf_counter() - started, 1)})
        if step["step"] == "window" and code == 0:
            rows = labelled_rows(settings["training_dir"])
            if rows is not None and rows < settings["min_labelled_rows"]:
                report.update(outcome="deferred", reasons=[f"only {rows} labelled training rows "
                                                           f"(< {settings['min_labelled_rows']})"])
                return _finish(report, settings, alert)
        if code != 0 and step["step"] in GATE_STEPS and code == 1:
            report.update(outcome="kept", reasons=[f"the new model failed the {step['step']} gate; production kept"])
            return _finish(report, settings, alert)
        if code != 0:
            report.update(outcome="failed", reasons=[f"step {step['step']} exited {code}"])
            return _finish(report, settings, alert)
        if step["step"] == "register":
            registry = read_json(Path(settings["reports_dir"]) / "registry_decision.json") or {}
            promoted = bool(registry.get("promoted"))
            report["registry"] = {k: registry.get(k) for k in ("promoted", "version", "production_version",
                                                               "reason")}
    report.update(outcome="deployed" if promoted else "kept",
                  reasons=[(report.get("registry") or {}).get("reason") or ("promoted" if promoted else "kept")])
    return _finish(report, settings, alert)


def _notify(alert, settings: dict, title: str, report: dict) -> list[str]:
    if not settings["notify"]:
        return []
    body = f"{title}\nReasons: {'; '.join(report.get('reasons') or []) or '-'}"
    return alert(title, body, {k: report.get(k) for k in ("period", "outcome", "registry", "steps")})


def _finish(report: dict, settings: dict, alert, notify: bool = True) -> dict:
    if notify:
        titles = {"deployed": "New denial model deployed", "kept": "Denial model retrained, production kept",
                  "deferred": "Denial model retraining deferred", "failed": "Denial model retraining FAILED"}
        report["notified"] = _notify(alert, settings, f"{titles[report['outcome']]} ({report['period']})", report)
    out = Path(settings["out_dir"])
    (out / report["period"]).mkdir(parents=True, exist_ok=True)
    (out / report["period"] / "retrain.json").write_text(json.dumps(report, indent=2, default=str) + "\n",
                                                         encoding="utf-8")
    with open(out / "history.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"at": report["at"], "period": report["period"], "outcome": report["outcome"],
                             "version": (report.get("registry") or {}).get("version")}) + "\n")
    logger.info("Retraining %s: %s (%s)", report["period"], report["outcome"], "; ".join(report["reasons"]))
    return report


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description="Denial-model retraining loop")
    parser.add_argument("--period", required=True, help="the month monitoring looked at, YYYY-MM")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--force", action="store_true", help="manual run: ignore the decision and the guards")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    report = run(load_params(args.params), args.period, force=args.force, dry_run=args.dry_run,
                 params_path=args.params)
    print(json.dumps({k: report[k] for k in ("period", "outcome", "reasons")}, indent=2))
    if report["outcome"] == "failed":
        raise SystemExit(1)
    return report


if __name__ == "__main__":  # pragma: no cover
    main()
