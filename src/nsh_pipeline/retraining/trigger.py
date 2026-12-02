"""Retraining trigger: turn a monitoring decision into an action, with guards (task assigner §2.6).

Input: reports/monitoring/<period>/decision.json (Raj, §2.4), e.g.
    {"period": "2025-09", "model_version": "v2026...", "retrain": true,
     "reasons": ["pr_auc 0.21 < 0.25"], "performance": {"labels_available": 1840, ...}, ...}

Action, checked in this order:
    skip     monitoring says no retrain is needed
    defer    retraining is needed but a guard blocks it:
               too_few_labels   fewer than retraining.min_labels labelled swipes in the period
               already_done     this period was already retrained for the same production model
               cooldown         the last retrain started less than cooldown_days ago
               weekly_limit     max_runs_per_week retrains already started in the last 7 days
    retrain  go (--force skips the guards, never the "retrain: false" check)

Every handled decision is appended to the history file (one JSON line), which is how the guards
remember earlier runs. In CI the file is carried from run to run by the Actions cache.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

DEFAULTS = {
    "cooldown_days": 3,
    "max_runs_per_week": 2,
    "min_labels": 500,
    "stream_dir": "data/stream",
    "monitoring_dir": "reports/monitoring",
    "window_dir": "data/retraining/window",
    "out_dir": "reports/retraining",
    "history_file": "reports/retraining/history.jsonl",
    "monitor_cmd": "python -m nsh_pipeline.monitoring.run --period {period} --params {params}",
    "pipeline": [],
    "reports_dir": "reports/model",
    "deploy_workflow": "deploy.yml",
    "deploy_inputs": {},
    "deploy_wait_minutes": 20,
    "notify_on_skip": False,
    "log_mlflow": True,
}

RETRAIN, SKIP, DEFER = "retrain", "skip", "defer"
RETRAIN_STARTED = "retrain"        # history "action" of a retrain that started (counts for the guards)


def retraining_settings(params: dict) -> dict:
    """params.yaml -> retraining, with defaults filled in."""
    settings = {**DEFAULTS, **(params.get("retraining") or {})}
    for key in ("cooldown_days", "max_runs_per_week", "min_labels"):
        if float(settings[key]) < 0:
            raise ValueError(f"retraining.{key} must be >= 0, got {settings[key]}")
    return settings


@dataclass
class TriggerDecision:
    action: str                                   # retrain | skip | defer
    period: str
    model_version: str | None
    reasons: list[str] = field(default_factory=list)     # why monitoring asked for a retrain
    guard: str | None = None                      # which guard deferred it
    detail: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def decision_path(period: str, monitoring_dir) -> Path:
    return Path(monitoring_dir) / period / "decision.json"


def read_decision(period: str, monitoring_dir) -> dict:
    path = decision_path(period, monitoring_dir)
    if not path.exists():
        raise FileNotFoundError(f"No monitoring decision at {path}: run monitoring for {period} first")
    return json.loads(path.read_text(encoding="utf-8"))


def labels_available(decision: dict) -> int | None:
    """Labelled swipes behind the decision: an int, or None when monitoring did not count them.

    Accepts the count (int) or a flag (bool) under performance.labels_available; False counts as 0.
    """
    value = (decision.get("performance") or {}).get("labels_available")
    if value is None or value is True:
        return None
    return int(value)


def parse_time(value: str) -> datetime:
    moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def read_history(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_history(path, entry: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, default=str) + "\n")


def started_retrains(history: list[dict]) -> list[dict]:
    return [entry for entry in history if entry.get("action") == RETRAIN_STARTED]


def evaluate_trigger(decision: dict, history: list[dict], settings: dict, *, now: datetime | None = None,
                     force: bool = False, label_count: int | None = None) -> TriggerDecision:
    """Pure logic: retrain, skip or defer (see the module docstring for the order of checks).

    `label_count` is used when the decision itself does not say how many labels it had.
    """
    now = now or datetime.now(timezone.utc)
    period = str(decision.get("period"))
    version = decision.get("model_version")
    reasons = [str(r) for r in decision.get("reasons") or []]
    result = TriggerDecision(SKIP, period, version, reasons)

    if not decision.get("retrain"):
        result.detail = "monitoring: no drift or decay above the thresholds"
        return result
    result.action = RETRAIN
    if force:
        result.detail = "forced: guards skipped"
        return result

    labels = labels_available(decision)
    labels = label_count if labels is None else labels
    if labels is not None and labels < int(settings["min_labels"]):
        return _defer(result, "too_few_labels", f"{labels} labelled swipes < min_labels {settings['min_labels']}")

    started = started_retrains(history)
    if any(e.get("period") == period and e.get("model_version") == version for e in started):
        return _defer(result, "already_done", f"{period} was already retrained for production {version}")

    times = sorted(parse_time(e["at"]) for e in started)
    cooldown = timedelta(days=float(settings["cooldown_days"]))
    if times and now - times[-1] < cooldown:
        return _defer(result, "cooldown",
                      f"last retrain {times[-1]:%Y-%m-%d %H:%M} UTC < cooldown_days {settings['cooldown_days']} ago")

    week = [t for t in times if now - t < timedelta(days=7)]
    if len(week) >= int(settings["max_runs_per_week"]):
        return _defer(result, "weekly_limit",
                      f"{len(week)} retrains in the last 7 days >= max_runs_per_week {settings['max_runs_per_week']}")

    result.detail = "; ".join(reasons) or "monitoring asked for a retrain"
    return result


def _defer(result: TriggerDecision, guard: str, detail: str) -> TriggerDecision:
    result.action, result.guard, result.detail = DEFER, guard, detail
    return result
