"""Saved and scheduled reports: store, schedule maths, emails, run_due, and the /reports endpoints."""
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from nsh_pipeline.api import reports
from nsh_pipeline.api.app import DEFAULTS, build_runner, create_app, run_saved_sql
from nsh_pipeline.api.auth import User
from nsh_pipeline.api.engine import FakeEngine, GoldenEngine
from nsh_pipeline.api.reports import (
    ReportStore, is_due, new_report, next_run, report_email, result_csv, run_due, send_report_email,
)

from tests.api.test_app import IAP, USERS, StubDenialModel

UTC = timezone.utc
TEMPLATES = [{"name": "Monthly MLR report", "domain": "reserves", "question": "Produce the monthly MLR report"},
             {"name": "Denials by category", "domain": "cards", "question": "Denial rate by service category?"}]


def at(*args) -> datetime:
    return datetime(*args, tzinfo=UTC)


# --- schedule maths ---------------------------------------------------------------------------------

@pytest.mark.parametrize("schedule, after, expected", [
    ({"frequency": "daily", "hour_utc": 7}, at(2026, 12, 4, 6), at(2026, 12, 4, 7)),
    ({"frequency": "daily", "hour_utc": 7}, at(2026, 12, 4, 7), at(2026, 12, 5, 7)),            # strictly after
    ({"frequency": "weekly", "weekday": 0, "hour_utc": 7}, at(2026, 12, 4, 12), at(2026, 12, 7, 7)),  # Fri -> Mon
    ({"frequency": "weekly", "weekday": 4, "hour_utc": 7}, at(2026, 12, 4, 12), at(2026, 12, 11, 7)),  # same day passed
    ({"frequency": "monthly", "day": 1, "hour_utc": 7}, at(2026, 12, 4, 12), at(2027, 1, 1, 7)),    # year rollover
    ({"frequency": "monthly", "day": 15, "hour_utc": 7}, at(2026, 12, 4, 12), at(2026, 12, 15, 7)),
])
def test_next_run(schedule, after, expected):
    assert next_run(schedule, after) == expected


def test_unknown_frequency_is_rejected():
    with pytest.raises(ValueError, match="frequency"):
        next_run({"frequency": "hourly"}, at(2026, 1, 1))


def test_is_due_uses_the_last_run_or_the_scheduling_time():
    report = {**new_report("a@x.com", "internal", "r", "q", "SELECT 1", None, now=at(2026, 12, 1)),
              "schedule": {"frequency": "daily", "hour_utc": 7, "since": "2026-12-04T08:00:00+00:00"}}
    assert not is_due(report, at(2026, 12, 4, 23))           # scheduled after today's 07:00
    assert is_due(report, at(2026, 12, 5, 7))
    report["last_run_at"] = "2026-12-05T07:00:05+00:00"
    assert not is_due(report, at(2026, 12, 5, 23)) and is_due(report, at(2026, 12, 6, 7, 1))
    assert not is_due({**report, "schedule": None}, at(2030, 1, 1))


# --- store, emails, run_due -------------------------------------------------------------------------

def test_store_saves_lists_and_deletes(tmp_path):
    store = ReportStore(tmp_path / "api" / "reports.json")
    assert store.list() == [] and store.get("x") is None
    mine = store.save(new_report("a@x.com", "internal", "Mine", "q", "SELECT 1", None))
    store.save(new_report("b@x.com", "internal", "Theirs", "q", "SELECT 2", None))
    assert [r["name"] for r in store.list(owner="a@x.com")] == ["Mine"] and len(store.list()) == 2
    store.save({**mine, "name": "Renamed"})
    assert store.get(mine["id"])["name"] == "Renamed" and len(store.list()) == 2
    assert store.delete(mine["id"]) is True and store.delete(mine["id"]) is False


def test_report_email_body_and_csv():
    report = new_report("a@x.com", "internal", "Denials", "Denial rate by category?", "SELECT 1", None)
    result = {"status": "ok", "summary": "Highest for Dental.", "columns": ["c", "v"],
              "rows": [[f"r{i}", i] for i in range(30)], "sql": "SELECT 1", "data_version": "data-v2.0"}
    subject, body = report_email(report, result)
    assert subject == "NSH report: Denials" and "Highest for Dental." in body and "5 more rows" in body
    assert "data-v2.0" in body and "governed warehouse views" in body
    assert result_csv(["c", "v"], [["a", 1]]) == b"c,v\r\na,1\r\n"
    failed_subject, failed_body = report_email(report, {"status": "refused", "reasons": ["no access"]})
    assert failed_subject.endswith("(not produced)") and "no access" in failed_body


def test_send_report_email_logs_without_smtp_and_sends_with_it(monkeypatch):
    assert send_report_email(["a@x.com"], "s", "b", None, env={}) is False
    sent = []

    class FakeSMTP:
        def __init__(self, host, port, timeout):
            sent.append((host, port))

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def starttls(self):
            pass

        def login(self, user, password):
            sent.append(("login", user))

        def send_message(self, message):
            sent.append(("to", message["To"], [p.get_filename() for p in message.iter_attachments()]))

    monkeypatch.setattr(reports.smtplib, "SMTP", FakeSMTP)
    env = {"SMTP_HOST": "smtp.example.com", "SMTP_USER": "bot@example.com", "SMTP_PASSWORD": "x"}
    assert send_report_email(["a@x.com", "b@x.com"], "s", "b", b"c\n", "r.csv", env=env) is True
    assert sent == [("smtp.example.com", 587), ("login", "bot@example.com"), ("to", "a@x.com, b@x.com", ["r.csv"])]

    class BrokenSMTP(FakeSMTP):
        def starttls(self):
            raise OSError("no route")

    monkeypatch.setattr(reports.smtplib, "SMTP", BrokenSMTP)
    assert send_report_email(["a@x.com"], "s", "b", None, env=env) is False  # never raises


def test_run_due_runs_and_emails_due_reports_only(tmp_path):
    store = ReportStore(tmp_path / "reports.json")
    due = store.save({**new_report("a@x.com", "internal", "Due", "q", "SELECT 1", None, now=at(2026, 12, 1)),
                      "schedule": {"frequency": "daily", "hour_utc": 7, "recipients": ["a@x.com"],
                                   "since": "2026-12-01T00:00:00+00:00"}})
    store.save({**new_report("a@x.com", "internal", "Unscheduled", "q", "SELECT 1", None, now=at(2026, 12, 1))})
    outbox = []
    runs = run_due(store, lambda report: {"status": "ok", "summary": "s", "columns": ["c"], "rows": [[1]]},
                   now=at(2026, 12, 4, 8), send=lambda *args, **kwargs: outbox.append(args) or True)
    assert [r["name"] for r in runs] == ["Due"] and runs[0]["sent"] is True
    assert outbox[0][0] == ["a@x.com"] and outbox[0][3] == b"c\r\n1\r\n"
    assert store.get(due["id"])["last_run_at"] == "2026-12-04T08:00:00+00:00"
    assert run_due(store, lambda report: {}, now=at(2026, 12, 4, 9), send=lambda *a, **k: True) == []


# --- engines and runners ----------------------------------------------------------------------------

def test_golden_engine_reruns_only_golden_sql_for_internal_users():
    engine = GoldenEngine([{"question": "q", "golden_sql": "SELECT 1 AS one"}], connection=_FakeCon())
    internal, broker = User("a@x.com", "internal"), User("b@x.com", "broker", ("C1",))
    assert engine.run_sql("SELECT 1   AS one", internal).status == "ok"           # whitespace-insensitive
    assert engine.run_sql("SELECT 2", internal).status == "refused"
    assert engine.run_sql("SELECT 1 AS one", broker).status == "refused"


class _FakeCon:
    def execute(self, sql):
        class Cursor:
            description = [("one",)]

            def fetchall(self):
                return [(1,)]
        return Cursor()


def test_run_saved_sql_falls_back_to_the_question_and_never_raises():
    class AskOnly:
        def ask(self, question, user, *, history=None):
            return FakeEngine().ask(question, user)

    class Crashing:
        def run_sql(self, sql, user, *, question=""):
            raise RuntimeError("boom")

    report = {"id": "r1", "question": "Denial rate by category?", "sql": "SELECT 1"}
    assert run_saved_sql(AskOnly(), report, User("a@x.com", "internal")).status == "ok"
    assert run_saved_sql(Crashing(), report, User("a@x.com", "internal")).status == "failed"


def test_build_runner_runs_as_the_owner():
    runner = build_runner({**DEFAULTS, "users": USERS}, FakeEngine())
    assert runner({"owner": "analyst@example.com", "question": "q", "sql": "SELECT x"})["status"] == "ok"
    assert runner({"owner": "gone@example.com", "question": "q", "sql": "SELECT x"})["status"] == "refused"


# --- endpoints --------------------------------------------------------------------------------------

def make(tmp_path, denial_model=None):
    settings = {**DEFAULTS, "users": USERS, "trust_iap_header": True, "report_templates": TEMPLATES,
                "reports_file": str(tmp_path / "reports.json"), "feedback_file": str(tmp_path / "fb.jsonl")}
    return TestClient(create_app(settings, FakeEngine(), denial_model=denial_model))


def headers(email="analyst@example.com"):
    return {IAP: f"accounts.google.com:{email}"}


def test_report_lifecycle_through_the_api(tmp_path):
    client = make(tmp_path)
    assert [t["name"] for t in client.get("/reports/templates", headers=headers()).json()][0] == "Monthly MLR report"
    created = client.post("/reports", headers=headers(), json={
        "name": "Denials", "question": "Denial rate by service category?", "sql": "SELECT 1",
        "chart": {"type": "bar", "x": "service_category", "y": ["denial_rate"]}})
    assert created.status_code == 201
    report_id = created.json()["id"]
    assert created.json()["next_run_at"] is None and created.json()["chart"]["type"] == "bar"
    run = client.post(f"/reports/{report_id}/run", headers=headers()).json()
    assert run["status"] == "ok" and run["chart"]["type"] == "bar" and run["sql"] == "SELECT 1"
    scheduled = client.post(f"/reports/{report_id}/schedule", headers=headers(),
                            json={"frequency": "monthly", "day": 1, "hour_utc": 6, "recipients": ["cfo@example.com"]})
    body = scheduled.json()
    assert body["schedule"]["frequency"] == "monthly" and body["next_run_at"].endswith("06:00:00+00:00")
    listed = client.get("/reports", headers=headers()).json()
    assert [r["id"] for r in listed] == [report_id] and listed[0]["last_status"] == "ok"
    assert client.post(f"/reports/{report_id}/schedule", headers=headers()).json()["schedule"] is None
    bad = client.post(f"/reports/{report_id}/schedule", headers=headers(), json={"frequency": "hourly"})
    assert bad.status_code == 422
    assert client.delete(f"/reports/{report_id}", headers=headers()).status_code == 204
    assert client.get("/reports", headers=headers()).json() == []


def test_reports_are_private_to_their_owner(tmp_path):
    client = make(tmp_path)
    report_id = client.post("/reports", headers=headers(), json={"name": "Mine", "question": "q",
                                                                  "sql": "SELECT 1"}).json()["id"]
    other = headers("broker@example.com")
    assert client.get("/reports", headers=other).json() == []
    assert client.post(f"/reports/{report_id}/run", headers=other).status_code == 404
    assert client.delete(f"/reports/{report_id}", headers=other).status_code == 404


def test_whoami_and_predict_schema(tmp_path, stub_model_dir):
    from nsh_pipeline.api.denial import DenialModel
    from nsh_pipeline.modeling.artifacts import load_model

    pipeline, _ = load_model(stub_model_dir / "best")
    model = DenialModel(pipeline, "v1", 0.4, "logistic_regression", "dir")
    client = make(tmp_path, denial_model=model)
    assert client.get("/whoami", headers=headers()).json()["can_predict"] is True
    assert client.get("/whoami", headers=headers("hr@example.com")).json()["can_predict"] is False
    schema = client.get("/predict/schema", headers=headers()).json()
    assert schema["threshold"] == 0.4 and "amount_usd" in schema["numeric"]
    assert "Dental" in schema["categorical"]["service_category"]
    assert client.get("/predict/schema", headers=headers("hr@example.com")).status_code == 403
    assert StubDenialModel().info()["version"]  # the stub used elsewhere still matches the contract
