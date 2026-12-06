"""Saved and scheduled reports (final phase, Het; scoping §5, §11).

A saved report keeps the question AND the SQL that answered it. Re-running it executes that same SQL
on the current data (through the engine's validated `run_sql`), so a report re-runs deterministically:
the numbers change only when the data does, never because the LLM wrote a different query.

    store     ReportStore: a local JSON file (`api.reports_file`). On Cloud Run the same methods are backed
              by Firestore (api/firestore.py, Hiral; API_STORE_BACKEND=firestore); nothing else changes.
    schedule  daily | weekly (weekday 0 = Monday) | monthly (day 1-28), at hour_utc, to recipients.
    run_due   re-runs every report whose scheduled time has passed since its last run and emails it.
              Cloud Scheduler starts the Cloud Run job arp-reports every hour (Hiral, deploy/reports_job.sh):
                python -m nsh_pipeline.api.reports run-due --params params.yaml
              SMTP settings as for pipeline alerts (SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD,
              ALERT_EMAIL_FROM); without them the email is logged instead of sent.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import os
import smtplib
import threading
import uuid
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path

logger = logging.getLogger(__name__)

FREQUENCIES = ("daily", "weekly", "monthly")
EMAIL_ROWS = 25          # rows of the result written into the email body (the CSV has all of them)
SMTP_TIMEOUT_SECONDS = 15


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")


def _parse(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


class ReportStore:
    """Saved reports in one JSON file (thread-safe, written atomically)."""

    def __init__(self, path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def _read(self) -> list[dict]:
        if not self.path.exists():
            return []
        return json.loads(self.path.read_text(encoding="utf-8")).get("reports", [])

    def _write(self, reports: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"reports": reports}, indent=2, default=str) + "\n", encoding="utf-8")
        tmp.replace(self.path)

    def list(self, owner: str | None = None) -> list[dict]:
        with self._lock:
            reports = self._read()
        return [r for r in reports if owner is None or r["owner"] == owner]

    def get(self, report_id: str) -> dict | None:
        return next((r for r in self.list() if r["id"] == report_id), None)

    def save(self, report: dict) -> dict:
        with self._lock:
            reports = [r for r in self._read() if r["id"] != report["id"]] + [report]
            self._write(reports)
        return report

    def delete(self, report_id: str) -> bool:
        with self._lock:
            reports = self._read()
            kept = [r for r in reports if r["id"] != report_id]
            self._write(kept)
        return len(kept) < len(reports)


def new_report(owner: str, role: str, name: str, question: str, sql: str, chart: dict | None,
               now: datetime | None = None) -> dict:
    return {"id": uuid.uuid4().hex[:12], "owner": owner, "role": role, "name": name, "question": question,
            "sql": sql, "chart": chart, "created_at": _iso(now or utc_now()), "last_run_at": None,
            "last_status": None, "schedule": None}


def next_run(schedule: dict, after: datetime) -> datetime:
    """The first scheduled time strictly after `after` (UTC)."""
    after = after.astimezone(timezone.utc)
    hour = int(schedule.get("hour_utc", 7))
    candidate = after.replace(hour=hour, minute=0, second=0, microsecond=0)
    frequency = schedule["frequency"]
    if frequency == "daily":
        return candidate if candidate > after else candidate + timedelta(days=1)
    if frequency == "weekly":
        candidate += timedelta(days=(int(schedule.get("weekday", 0)) - candidate.weekday()) % 7)
        return candidate if candidate > after else candidate + timedelta(days=7)
    if frequency == "monthly":
        day = int(schedule.get("day", 1))
        candidate = candidate.replace(day=day)
        if candidate <= after:
            year, month = (candidate.year + 1, 1) if candidate.month == 12 else (candidate.year, candidate.month + 1)
            candidate = candidate.replace(year=year, month=month)
        return candidate
    raise ValueError(f"Unknown frequency {frequency!r}; expected one of {FREQUENCIES}")


def is_due(report: dict, now: datetime) -> bool:
    """True when a scheduled time has passed since the report last ran (or since it was scheduled)."""
    schedule = report.get("schedule")
    if not schedule:
        return False
    since = _parse(report.get("last_run_at")) or _parse(schedule.get("since")) or _parse(report["created_at"])
    return next_run(schedule, since) <= now


def result_csv(columns: list[str], rows: list[list]) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(columns)
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def report_email(report: dict, result: dict) -> tuple[str, str]:
    """Subject and plain-text body for one scheduled run (the full result goes as a CSV attachment)."""
    subject = f"NSH report: {report['name']}"
    if result.get("status") != "ok":
        reason = result.get("error") or "; ".join(result.get("reasons") or []) or result.get("clarification") or ""
        return subject + " (not produced)", f"The scheduled report could not be produced: {reason}\n"
    lines = [report["name"], "", result.get("summary") or "", ""]
    columns, rows = result.get("columns") or [], result.get("rows") or []
    lines.append(" | ".join(columns))
    lines += [" | ".join("" if v is None else str(v) for v in row) for row in rows[:EMAIL_ROWS]]
    if len(rows) > EMAIL_ROWS:
        lines.append(f"... {len(rows) - EMAIL_ROWS} more rows in the attached CSV")
    lines += ["", f"Question: {report['question']}", f"SQL: {result.get('sql') or report['sql']}",
              f"Data version: {result.get('data_version')}",
              "Every number was computed by SQL on the governed warehouse views."]
    return subject, "\n".join(lines) + "\n"


def send_report_email(recipients: list[str], subject: str, body: str, attachment: bytes | None,
                      filename: str = "report.csv", env: dict | None = None) -> bool:
    """Email a report to its recipients; logged instead when SMTP is not configured. Never raises."""
    env = dict(os.environ if env is None else env)
    if not env.get("SMTP_HOST") or not recipients:
        logger.warning("REPORT EMAIL (SMTP not configured, logged only) to %s: %s\n%s", recipients, subject, body)
        return False
    message = EmailMessage()
    message["Subject"], message["To"] = subject, ", ".join(recipients)
    message["From"] = env.get("ALERT_EMAIL_FROM") or env.get("SMTP_USER") or "nsh-reports@localhost"
    message.set_content(body)
    if attachment is not None:
        message.add_attachment(attachment, maintype="text", subtype="csv", filename=filename)
    try:
        with smtplib.SMTP(env["SMTP_HOST"], int(env.get("SMTP_PORT") or 587), timeout=SMTP_TIMEOUT_SECONDS) as smtp:
            smtp.starttls()
            if env.get("SMTP_USER"):
                smtp.login(env["SMTP_USER"], env.get("SMTP_PASSWORD") or "")
            smtp.send_message(message)
        return True
    except Exception as exc:  # a report email must never stop the other reports
        logger.error("Report email failed (%s): %s", type(exc).__name__, subject)
        return False


def run_due(store: ReportStore, run_report, now: datetime | None = None, send=send_report_email) -> list[dict]:
    """Re-run and email every due report; returns one record per report run.

    run_report(report) -> the /ask-shaped result dict (status, summary, columns, rows, sql, data_version).
    """
    now = now or utc_now()
    runs = []
    for report in store.list():
        if not is_due(report, now):
            continue
        result = run_report(report)
        subject, body = report_email(report, result)
        attachment = result_csv(result.get("columns") or [], result.get("rows") or []) \
            if result.get("status") == "ok" else None
        sent = send(report["schedule"].get("recipients") or [], subject, body, attachment,
                    filename=f"{report['id']}.csv")
        store.save({**report, "last_run_at": _iso(now), "last_status": result.get("status")})
        runs.append({"report_id": report["id"], "name": report["name"], "status": result.get("status"), "sent": sent})
        logger.info("Scheduled report %s (%s): %s, email %s", report["id"], report["name"], result.get("status"),
                    "sent" if sent else "not sent")
    return runs


def main(argv=None) -> list[dict]:  # pragma: no cover - thin CLI over run_due (tested directly)
    from nsh_pipeline.api.app import api_settings, build_runner, default_stores
    from nsh_pipeline.api.engine import load_engine
    from nsh_pipeline.config import load_params

    parser = argparse.ArgumentParser(description="Saved reports: re-run and email the ones that are due.")
    parser.add_argument("command", choices=["run-due"])
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    params = load_params(args.params)
    settings = api_settings(params)
    runs = run_due(default_stores(settings)[1], build_runner(settings, load_engine(settings, params)))
    print(json.dumps(runs, indent=2))
    return runs


if __name__ == "__main__":  # pragma: no cover
    main()
