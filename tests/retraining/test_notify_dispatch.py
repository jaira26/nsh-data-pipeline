import json

import pytest

from nsh_pipeline.retraining import dispatch, notify
from tests.retraining.conftest import GITHUB_ENV, FakeGitHub

REPORT = {"period": "2025-09", "production_version_before": "v1", "window_label": "2024-01-01..2025-09-30",
          "trigger": {"reasons": ["pr_auc 0.18 < 0.20"], "guard": "cooldown", "detail": "last retrain 1 day ago"},
          "registry": {"version": "v2", "production_version": "v1", "reason": "rolled back: kept production v1"},
          "deploy": {"status": "succeeded", "run_url": "https://github.com/o/r/actions/runs/9"},
          "ci_run": "https://github.com/o/r/actions/runs/1", "mlflow_run_id": "abc", "error": "boom"}


@pytest.mark.parametrize("event, title, body", [
    ("triggered", "NSH retraining triggered for 2025-09", "pr_auc 0.18 < 0.20"),
    ("deferred", "NSH retraining deferred for 2025-09 (cooldown)", "last retrain 1 day ago"),
    ("promoted", "NSH retraining promoted v2", "Redeploy: succeeded"),
    ("deployed", "NSH deployment: v2 is live", "actions/runs/9"),
    ("kept", "NSH retraining kept production v1", "rolled back"),
    ("failed", "NSH retraining failed for 2025-09", "Error: boom"),
    ("skipped", "NSH retraining not needed for 2025-09", "Period: 2025-09"),
])
def test_message_per_outcome(event, title, body):
    got_title, got_body = notify.message(event, REPORT)
    assert got_title == title and body in got_body
    assert "Data window: 2024-01-01..2025-09-30" in got_body and "actions/runs/1" in got_body


def test_message_tolerates_an_empty_report():
    assert notify.message("failed", {})[0] == "NSH retraining failed for ?"
    with pytest.raises(ValueError):
        notify.message("party", {})


def test_cli_deployed_reads_the_deployment_record(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(notify, "send_alert", lambda title, body, env=None: sent.append((title, body)) or ["email"])
    deployment = {"model_version": "v3", "status": "succeeded", "url": "https://nsh.run.app", "revision": "r-7"}
    (tmp_path / "deployment.json").write_text(json.dumps(deployment))
    assert notify.main(["--event", "deployed", "--deployment", str(tmp_path / "deployment.json")]) == ["email"]
    assert sent[0][0] == "NSH deployment: v3 is live" and "https://nsh.run.app" in sent[0][1]


def test_cli_failed_without_report(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(notify, "send_alert", lambda title, body, env=None: sent.append((title, body)) or [])
    notify.main(["--event", "failed", "--report", str(tmp_path / "none.json"), "--error", "feed build failed"])
    assert "feed build failed" in sent[0][1]
    (tmp_path / "r.json").write_text(json.dumps({"period": "2025-08"}))
    notify.main(["--event", "kept", "--report", str(tmp_path / "r.json")])
    assert sent[1][0].startswith("NSH retraining kept")


def test_dispatch_needs_a_token():
    assert dispatch.dispatch_deploy({}, "deploy.yml")["status"] == "not_started"


def test_dispatch_starts_the_deploy_workflow_on_the_current_branch():
    github = FakeGitHub()
    result = dispatch.dispatch_deploy(GITHUB_ENV, "deploy.yml", {"model_version": "v2"}, request=github)
    method, url, payload = github.calls[0]
    assert result["status"] == "dispatched" and method == "POST"
    assert url == "https://api.github.com/repos/o/r/actions/workflows/deploy.yml/dispatches"
    assert payload == {"ref": "main", "inputs": {"model_version": "v2"}}


def test_dispatch_failure_is_reported_not_raised():
    result = dispatch.dispatch_deploy(GITHUB_ENV, "deploy.yml", request=FakeGitHub(dispatch_status=422))
    assert result["status"] == "dispatch_failed" and "HTTP 422" in result["detail"]


@pytest.mark.parametrize("conclusion, status", [("success", "succeeded"), ("failure", "deploy_failed")])
def test_wait_for_deploy_follows_the_run(conclusion, status):
    github = FakeGitHub(conclusion=conclusion)
    started = dispatch.dispatch_deploy(GITHUB_ENV, "deploy.yml", request=github)
    result = dispatch.wait_for_deploy(GITHUB_ENV, started, request=github, sleep=lambda s: None)
    assert result["status"] == status and result["run_url"].endswith("/runs/9")


def test_wait_for_deploy_times_out():
    github = FakeGitHub(conclusion=None)
    ticks = iter(range(0, 10_000, 600))
    started = dispatch.dispatch_deploy(GITHUB_ENV, "deploy.yml", request=github)
    result = dispatch.wait_for_deploy(GITHUB_ENV, started, timeout_minutes=20, request=github,
                                      sleep=lambda s: None, clock=lambda: next(ticks))
    assert result["status"] == "timed_out"
    assert dispatch.wait_for_deploy(GITHUB_ENV, {"status": "not_started"})["status"] == "not_started"
