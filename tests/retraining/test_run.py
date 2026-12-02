"""The loop end to end with stand-ins for monitoring, the feed and the model pipeline steps."""
import json
from datetime import datetime, timedelta, timezone

import mlflow
import pytest

from nsh_pipeline.modeling.tracking import RUN_TAGS_ENV, env_tags
from nsh_pipeline.retraining import run as loop
from nsh_pipeline.retraining.trigger import read_history
from tests.retraining.conftest import GITHUB_ENV, PERIOD, FakeGitHub, decision, sample_window, write_decision

NOW = datetime(2026, 12, 2, 9, tzinfo=timezone.utc)


class Pipeline:
    """Fake step runner. Monitoring writes `monitoring`; the model steps write reports like the real ones."""

    def __init__(self, root, monitoring: dict | None = None, promoted=True, backend="gcp", fail_step=None,
                 gate_blocked=None):
        self.root, self.monitoring, self.promoted, self.backend = root, monitoring, promoted, backend
        self.fail_step, self.gate_blocked = fail_step, gate_blocked
        self.commands, self.envs = [], []

    def __call__(self, command, env):
        name = loop.step_name(command)
        self.commands.append(command)
        self.envs.append(env)
        reports = self.root / "reports" / "model"
        reports.mkdir(parents=True, exist_ok=True)
        if name == "run" and self.monitoring is not None:     # nsh_pipeline.monitoring.run
            write_decision(self.root, self.monitoring)
        if name == self.fail_step:
            return 1
        if name == "evaluate":
            passed = self.gate_blocked != "validation"
            (reports / "validation.json").write_text(json.dumps(
                {"passed": passed, "model_name": "lr", "gate": [] if passed else
                 [{"metric": "pr_auc", "value": 0.1, "minimum": 0.2, "passed": False}]}))
            return 0 if passed else 1
        if name == "fairness":
            passed = self.gate_blocked != "bias"
            (reports / "bias.json").write_text(json.dumps({"passed": passed, "selected_model": "lr"}))
            return 0 if passed else 1
        if name == "promote":
            (reports / "registry_decision.json").write_text(json.dumps(
                {"promoted": self.promoted, "version": "v2" if self.promoted else None,
                 "production_version": "v2" if self.promoted else "v1", "backend": self.backend,
                 "reason": "promoted: candidate 0.31 > 0.22" if self.promoted else "rolled back: kept production v1"}))
        return 0

    @property
    def steps(self):
        return [loop.step_name(c) for c in self.commands]


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    (tmp_path / "data" / "stream" / PERIOD).mkdir(parents=True)
    return tmp_path


def params(**retraining) -> dict:
    return {"model": {"n_trials": 2, "mlflow": {"experiment": "nsh-test"}},
            "retraining": {"cooldown_days": 3, "max_runs_per_week": 2, "min_labels": 500, "log_mlflow": False,
                           **retraining}}


def run(pipeline, alerts, *, github=None, now=NOW, settings=None, **kwargs):
    return loop.run_loop(settings or params(), "params.yaml", env=GITHUB_ENV, runner=pipeline, builder=sample_window,
                         alert=alerts, request=github or FakeGitHub(), now=now, sleep=lambda s: None, **kwargs)


def test_baseline_period_is_not_retrained(workspace, alerts):
    pipeline = Pipeline(workspace, decision(retrain=False))
    report = run(pipeline, alerts)
    assert report["outcome"] == "skipped" and pipeline.steps == ["run"]
    assert alerts.sent == [] and not (workspace / "data" / "retraining").exists()
    saved = json.loads((workspace / "reports" / "retraining" / PERIOD / "retrain.json").read_text())
    assert saved["outcome"] == "skipped" and read_history("reports/retraining/history.jsonl")[-1]["action"] == "outcome"


def test_drift_retrains_promotes_and_redeploys_with_notifications(workspace, alerts):
    pipeline, github = Pipeline(workspace, decision()), FakeGitHub()
    report = run(pipeline, alerts, github=github)
    assert pipeline.steps == ["run", "train", "evaluate", "fairness", "promote"]
    assert report["outcome"] == "deployed" and report["registry"]["version"] == "v2"
    assert alerts.titles == ["NSH retraining triggered for 2025-07", "NSH retraining promoted v2",
                             "NSH deployment: v2 is live"]
    assert "pr_auc 0.18 < 0.20" in alerts.sent[0][1]
    assert github.calls[0][0] == "POST" and report["deploy"]["status"] == "succeeded"
    # the pipeline ran on the window, with few trials, and its MLflow runs get the trigger tags
    assert "--data-dir data/retraining/window" in pipeline.commands[1] and "--n-trials 2" in pipeline.commands[1]
    assert "--no-alerts" in pipeline.commands[-1]
    tags = env_tags(pipeline.envs[1])
    assert tags["trigger_reasons"].startswith("pr_auc 0.18") and tags["data_window"] == report["window_label"]
    assert RUN_TAGS_ENV not in pipeline.envs[0]   # monitoring is not part of the retrain
    assert [e["action"] for e in read_history("reports/retraining/history.jsonl")] == ["retrain", "outcome"]


def test_every_retrain_is_an_mlflow_run_with_reason_and_window(workspace, alerts):
    report = run(Pipeline(workspace, decision()), alerts, settings=params(log_mlflow=True))
    runs = mlflow.search_runs(experiment_names=["nsh-test"], output_format="pandas")
    retrain = runs[runs["tags.stage"] == "retraining"].iloc[0]
    assert retrain["run_id"] == report["mlflow_run_id"] and retrain["tags.outcome"] == "deployed"
    assert retrain["tags.data_window"] == report["window_label"] and "pr_auc" in retrain["tags.trigger_reasons"]
    assert retrain["tags.retrain_period"] == PERIOD and retrain["params.window_to"] == report["window"]["to"]


def test_not_better_keeps_production_and_does_not_deploy(workspace, alerts):
    github = FakeGitHub()
    report = run(Pipeline(workspace, decision(), promoted=False), alerts, github=github)
    assert report["outcome"] == "kept" and github.calls == []
    assert alerts.titles[-1] == "NSH retraining kept production v1"


@pytest.mark.parametrize("gate", ["validation", "bias"])
def test_blocked_gate_keeps_production(workspace, alerts, gate):
    pipeline = Pipeline(workspace, decision(), gate_blocked=gate)
    report = run(pipeline, alerts)
    assert report["outcome"] == "kept" and "promote" not in pipeline.steps
    assert "Nothing was pushed" in alerts.sent[-1][1]


def test_crash_is_a_failure_with_alert(workspace, alerts):
    report = run(Pipeline(workspace, decision(), fail_step="train"), alerts)
    assert report["outcome"] == "failed" and "train failed" in report["error"]
    assert alerts.titles[-1] == "NSH retraining failed for 2025-07"


def test_local_registry_promotion_does_not_redeploy(workspace, alerts):
    github = FakeGitHub()
    report = run(Pipeline(workspace, decision(), backend="local"), alerts, github=github)
    assert report["outcome"] == "promoted" and report["deploy"]["status"] == "not_started" and github.calls == []


def test_failed_redeploy_is_reported(workspace, alerts):
    report = run(Pipeline(workspace, decision()), alerts, github=FakeGitHub(conclusion="failure"))
    assert report["outcome"] == "promoted" and report["deploy"]["status"] == "deploy_failed"
    assert alerts.titles[-1] == "NSH retraining failed for 2025-07"


def test_second_run_in_the_cooldown_is_deferred_and_force_overrides(workspace, alerts):
    run(Pipeline(workspace, decision()), alerts)
    later = Pipeline(workspace, decision(version="v2"))
    report = run(later, alerts, now=NOW + timedelta(days=1))
    assert report["outcome"] == "deferred" and report["trigger"]["guard"] == "cooldown"
    assert later.steps == ["run"] and alerts.titles[-1].startswith("NSH retraining deferred")
    forced = run(Pipeline(workspace, decision(version="v2")), alerts, now=NOW + timedelta(days=1), force=True)
    assert forced["outcome"] == "deployed"


def test_dry_run_trains_nothing(workspace, alerts):
    pipeline = Pipeline(workspace, decision())
    assert run(pipeline, alerts, dry_run=True)["outcome"] == "dry_run" and pipeline.steps == ["run"]


def test_missing_monitoring_decision_fails(workspace, alerts):
    report = run(Pipeline(workspace, None), alerts)
    assert report["outcome"] == "failed" and "run monitoring" in report["error"]


def test_monitoring_crash_fails(workspace, alerts):
    report = run(Pipeline(workspace, decision(), fail_step="run"), alerts)
    assert report["outcome"] == "failed" and "monitoring" in report["error"]


def test_cli_skip_monitoring_and_exit_code(workspace, monkeypatch):
    for name in ("SLACK_WEBHOOK_URL", "SMTP_HOST", "GITHUB_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    write_decision(workspace, decision(retrain=False))
    (workspace / "params.yaml").write_text("retraining: {log_mlflow: false}\n")
    assert loop.main(["--skip-monitoring"])["outcome"] == "skipped"
    write_decision(workspace, decision())
    monkeypatch.setattr(loop, "run_command", lambda command, env: 1)
    with pytest.raises(SystemExit):
        loop.main(["--skip-monitoring", "--period", PERIOD, "--force"])


def test_step_names():
    assert loop.step_name("python -m nsh_pipeline.modeling.train --x 1") == "train"
    assert loop.step_name("./deploy.sh --now") == "./deploy.sh"


def test_env_tags_ignores_bad_values():
    assert env_tags({RUN_TAGS_ENV: "[1]"}) == {} and env_tags({RUN_TAGS_ENV: "{"}) == {} and env_tags({}) == {}
    assert env_tags({RUN_TAGS_ENV: '{"a": 1}'}) == {"a": 1}
