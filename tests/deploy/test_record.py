import json
from datetime import datetime, timezone

import pytest

from nsh_pipeline.deploy.record import alert, build_record, log_line, write_record

STAGE = {"model_version": "v20261204-182504-fa01231", "model_name": "logistic_regression", "threshold": 0.55,
         "data_version": "data-v2.0", "git_sha": "ee06083abc"}
NOW = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)


def record(status="deployed", **kwargs):
    return build_record(STAGE, status=status, service="arp-api", region="us-east1", image="img:tag",
                        revision="arp-api-new", previous_revision="arp-api-old", url="https://x", now=NOW, **kwargs)


def test_record_has_the_contract_fields():
    r = record(smoke={"passed": True, "checks": {"health": True}, "reasons": [], "predict_latency_ms": 80})
    for key in ("model_version", "image", "revision", "url", "status", "deployed_at"):  # task assigner 2.5
        assert r[key] is not None
    assert r["deployed_at"] == "2026-12-06T12:00:00+00:00" and r["smoke_test"]["passed"] and r["reason"] is None


def test_failed_smoke_test_becomes_the_reason():
    r = record("failed", smoke={"passed": False, "checks": {}, "reasons": ["serves model 'v-old'"]})
    assert r["reason"] == "serves model 'v-old'"


def test_unknown_status_is_refused():
    with pytest.raises(ValueError):
        record("maybe")


def test_write_keeps_the_latest_and_the_history(tmp_path):
    write_record(record(), tmp_path)
    write_record(record("rolled_back"), tmp_path)
    assert json.loads((tmp_path / "deployment.json").read_text())["status"] == "rolled_back"
    assert [json.loads(line)["status"] for line in (tmp_path / "history.jsonl").read_text().splitlines()] == [
        "deployed", "rolled_back"]


def test_log_line_severity():
    assert json.loads(log_line(record()))["severity"] == "INFO"
    line = json.loads(log_line(record("rolled_back")))
    assert line["severity"] == "ERROR" and line["event"] == "deployment" and line["model_version"]


def test_alert_without_channels_is_logged_only():
    assert alert(record("failed", reason="smoke test failed"), env={}) == []
