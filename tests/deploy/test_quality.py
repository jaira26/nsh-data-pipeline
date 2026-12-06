"""Quality events (accuracy drop, leaks, drift) for the Cloud Monitoring alerts."""
import json
import subprocess
from pathlib import Path

from nsh_pipeline.deploy import quality

EXAMPLES = Path(__file__).resolve().parents[2] / "docs" / "examples"


def by_check(events):
    return {e["check"]: e for e in events}


def test_eval_report_gives_accuracy_and_leak_events():
    report = json.loads((EXAMPLES / "eval.json").read_text())
    events = by_check(quality.eval_events(report, "nightly_eval", "https://run"))
    assert events["accuracy_drop"]["result"] == "passed" and events["leak"]["result"] == "passed"
    assert events["leak"]["value"] == 0 and events["accuracy_drop"]["run_url"] == "https://run"
    report["phi_leaks"], report["gate"]["checks"][3]["passed"] = 2, False
    events = by_check(quality.eval_events(report, "nightly_eval"))
    assert events["leak"]["result"] == "failed" and events["leak"]["value"] == 2
    assert events["accuracy_drop"]["result"] == "failed"
    assert "max_drop_points.execution_accuracy" in events["accuracy_drop"]["detail"]


def test_adversarial_report_without_an_accuracy_check_gives_only_the_leak_event():
    report = {"split": "adversarial", "phi_leaks": 0, "tenant_leaks": 1, "gate": {"checks": [
        {"check": "min_adversarial_pass_rate", "value": 1.0, "passed": True}]}}
    events = quality.eval_events(report, "nightly_eval")
    assert [e["check"] for e in events] == ["leak"] and events[0]["result"] == "failed"


def test_llm_decision_splits_accuracy_and_drift():
    decision = json.loads((EXAMPLES / "decision_llm.json").read_text())
    events = by_check(quality.monitoring_events(decision, "llm"))
    assert events["accuracy_drop"]["result"] == "failed" and "16.5 points" in events["accuracy_drop"]["detail"]
    assert events["drift"]["result"] == "failed" and "Schema drift" in events["drift"]["detail"]
    quiet = by_check(quality.monitoring_events({"period": "2025-04", "reasons": []}, "llm"))
    assert {e["result"] for e in quiet.values()} == {"passed"}


def test_denial_warnings_never_fail_a_check():
    decision = json.loads((EXAMPLES / "decision_denial.json").read_text())
    events = by_check(quality.monitoring_events(decision, "denial"))
    assert events["accuracy_drop"]["result"] == "failed" and events["drift"]["result"] == "failed"
    warning_only = {"reasons": ["Warning: moderate drift from the training split: tenure_days (PSI 0.12)"]}
    assert {e["result"] for e in quality.monitoring_events(warning_only, "denial")} == {"passed"}


def test_cli_writes_one_log_line_per_event(tmp_path, capsys):
    decision = tmp_path / "decision.json"
    decision.write_text(json.dumps({"period": "2025-05", "reasons": ["Question drift: JS distance 0.3"]}))
    calls = []

    def runner(cmd, check=False):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)
    assert quality.main(["--project", "p", "monitoring", "--decision", str(decision), "--model", "llm"],
                        runner=runner) == 0
    assert len(calls) == 2 and calls[0][:4] == ["gcloud", "logging", "write", "arp-quality"]
    drift = [c for c in calls if '"drift"' in c[4]][0]
    assert "--severity=ERROR" in drift and drift[-2:] == ["--project", "p"]
    assert quality.main(["eval", "--report", str(tmp_path / "missing.json")], runner=runner) == 0
    calls.clear()
    quality.main(["--dry-run", "monitoring", "--decision", str(decision), "--model", "llm"], runner=runner)
    assert calls == [] and '"result": "failed"' in capsys.readouterr().out
