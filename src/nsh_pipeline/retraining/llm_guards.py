"""Guards for the LLM retrain (final phase, Hiral): params.yaml -> llm_retraining.

    cooldown_days              no new fine-tuning job within this many days of the last one
    max_runs_per_week          at most this many jobs in any 7 days
    min_new_golden_questions   the golden set must have grown by this many questions since the last job (a new
                               month of data brings new golden answers; without them a retrain learns nothing new)

The history is one JSON line per decision (--history); monitor-and-retrain keeps it in GCS next to the denial
model's history (state/retraining/llm_history.jsonl), so the guards hold across runs. Only jobs that were started
("submitted") count for the cooldown and the weekly limit; a "deferred" or "blocked" decision is recorded but starts
nothing.

    python -m nsh_pipeline.retraining.llm_guards check  --history H [--questions evals/questions.jsonl]
    python -m nsh_pipeline.retraining.llm_guards record --history H --result submitted|deferred|blocked|failed
           [--period 2025-05] [--questions evals/questions.jsonl]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from nsh_pipeline.config import load_params

DEFAULTS = {"cooldown_days": 7, "max_runs_per_week": 1, "min_new_golden_questions": 0}
STARTED = "submitted"


def guard_settings(params: dict) -> dict:
    return {**DEFAULTS, **(params.get("llm_retraining") or {})}


def read_history(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def count_questions(path) -> int:
    path = Path(path)
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def _when(entry: dict) -> datetime:
    return datetime.fromisoformat(entry["at"])


def check(history: list[dict], settings: dict, n_questions: int, now: datetime | None = None) -> dict:
    """{"allowed", "reasons", "new_golden_questions"} for a retrain decided at `now`."""
    now = now or datetime.now(timezone.utc)
    started = [e for e in history if e.get("result") == STARTED]
    reasons = []
    if started:
        last = max(started, key=_when)
        if now - _when(last) < timedelta(days=settings["cooldown_days"]):
            reasons.append(f"cooldown: last fine-tuning job {_when(last):%Y-%m-%d} is within "
                           f"{settings['cooldown_days']} days")
        week = [e for e in started if now - _when(e) < timedelta(days=7)]
        if len(week) >= settings["max_runs_per_week"]:
            reasons.append(f"weekly limit: {len(week)} job(s) in the last 7 days (max {settings['max_runs_per_week']})")
        new = n_questions - int(last.get("n_questions") or 0)
    else:
        new = n_questions
    if new < settings["min_new_golden_questions"]:
        reasons.append(f"only {new} new golden question(s) since the last job "
                       f"(min {settings['min_new_golden_questions']})")
    return {"allowed": not reasons, "reasons": reasons, "new_golden_questions": new}


def record(path, result: str, n_questions: int, period: str | None = None, reasons=None,
           now: datetime | None = None) -> dict:
    entry = {"at": (now or datetime.now(timezone.utc)).isoformat(timespec="seconds"), "result": result,
             "period": period, "n_questions": n_questions, "reasons": list(reasons or [])}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
    return entry


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", default="params.yaml")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "record"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--history", required=True)
        cmd.add_argument("--questions", default=None, help="default: params golden.out")
        if name == "record":
            cmd.add_argument("--result", required=True, choices=["submitted", "deferred", "blocked", "failed"])
            cmd.add_argument("--period")
            cmd.add_argument("--reason", action="append", default=[])
    args = parser.parse_args(argv)
    params = load_params(args.params)
    questions = args.questions or (params.get("golden") or {}).get("out", "evals/questions.jsonl")
    n = count_questions(questions)
    if args.command == "check":
        out = check(read_history(args.history), guard_settings(params), n)
    else:
        out = record(args.history, args.result, n, args.period, args.reason)
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
