"""The denial-model retraining loop with a fake pipeline: every outcome, the guards and the notifications."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from nsh_pipeline.retraining import run as loop

NOW = datetime(2025, 7, 15, tzinfo=timezone.utc)
PERIOD = "2025-06"


@pytest.fixture
def params(tmp_path):
    return {"retraining": {"decision_dir": str(tmp_path / "monitoring"), "out_dir": str(tmp_path / "retraining"),
                           "training_dir": str(tmp_path / "training"), "reports_dir": str(tmp_path / "reports"),
                           "min_labelled_rows": 100}}


def decide(params, retrain=True, reasons=("PSI 0.31 on amount_usd",)):
    folder = Path(params["retraining"]["decision_dir"]) / PERIOD
    folder.mkdir(parents=True)
    (folder / "decision.json").write_text(json.dumps({"period": PERIOD, "retrain": retrain,
                                                      "reasons": list(reasons)}))


class FakePipeline:
    """Runs no code: writes what each phase-2 step would write and returns its exit code."""

    def __init__(self, params, rows=1000, codes=None, promoted=True):
        self.settings, self.rows, self.codes, self.promoted, self.ran = params["retraining"], rows, codes or {}, \
            promoted, []

    def __call__(self, cmd, check=False):
        module = cmd[2]
        self.ran.append(module)
        if module == "nsh_pipeline.stream.window":
            folder = Path(self.settings["training_dir"])
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "dataset_card.json").write_text(json.dumps({"splits": {"train": {"rows": self.rows}}}))
        if module == "nsh_pipeline.registry.promote":
            folder = Path(self.settings["reports_dir"])
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "registry_decision.json").write_text(json.dumps(
                {"promoted": self.promoted, "version": "v2", "production_version": "v2" if self.promoted else "v1",
                 "reason": "better PR-AUC" if self.promoted else "not better than production"}))
        return SimpleNamespace(returncode=self.codes.get(module, 0))


class Alerts(list):
    def __call__(self, title, body, details=None):
        self.append(title)
        return ["email"]


def test_no_decision_or_no_retrain_is_skipped_quietly(params):
    alerts = Alerts()
    assert loop.run(params, PERIOD, runner=FakePipeline(params), alert=alerts, now=NOW)["outcome"] == "skipped"
    decide(params, retrain=False)
    report = loop.run(params, PERIOD, runner=FakePipeline(params), alert=alerts, now=NOW)
    assert report["outcome"] == "skipped" and "did not ask" in report["reasons"][0] and alerts == []


def test_drift_retrains_and_deploys(params):
    decide(params)
    pipeline, alerts = FakePipeline(params), Alerts()
    report = loop.run(params, PERIOD, runner=pipeline, alert=alerts, now=NOW)
    assert report["outcome"] == "deployed" and report["registry"]["version"] == "v2"
    assert pipeline.ran[:5] == ["nsh_pipeline.stream.window", "nsh_pipeline.modeling.train",
                                "nsh_pipeline.modeling.evaluate", "nsh_pipeline.modeling.fairness",
                                "nsh_pipeline.registry.promote"]
    assert alerts == [f"Denial model retraining triggered ({PERIOD})", f"New denial model deployed ({PERIOD})"]
    saved = json.loads((Path(params["retraining"]["out_dir"]) / PERIOD / "retrain.json").read_text())
    assert saved["outcome"] == "deployed" and saved["notified"] == ["email"]


def test_not_better_keeps_production_and_skips_scoring(params):
    decide(params)
    pipeline = FakePipeline(params, promoted=False)
    report = loop.run(params, PERIOD, runner=pipeline, alert=Alerts(), now=NOW)
    assert report["outcome"] == "kept" and "not better" in report["reasons"][0]
    assert "nsh_pipeline.scoring.run" not in pipeline.ran


@pytest.mark.parametrize("module, step", [("nsh_pipeline.modeling.evaluate", "validate_model"),
                                          ("nsh_pipeline.modeling.fairness", "model_bias")])
def test_a_failed_gate_keeps_production(params, module, step):
    decide(params)
    pipeline = FakePipeline(params, codes={module: 1})
    report = loop.run(params, PERIOD, runner=pipeline, alert=Alerts(), now=NOW)
    assert report["outcome"] == "kept" and step in report["reasons"][0]
    assert "nsh_pipeline.registry.promote" not in pipeline.ran


def test_a_crash_fails_and_alerts(params):
    decide(params)
    alerts = Alerts()
    report = loop.run(params, PERIOD, runner=FakePipeline(params, codes={"nsh_pipeline.modeling.train": 2}),
                      alert=alerts, now=NOW)
    assert report["outcome"] == "failed" and alerts[-1] == f"Denial model retraining FAILED ({PERIOD})"


def test_too_few_labels_defers(params):
    decide(params)
    report = loop.run(params, PERIOD, runner=FakePipeline(params, rows=10), alert=Alerts(), now=NOW)
    assert report["outcome"] == "deferred" and "labelled" in report["reasons"][0]


def test_cooldown_and_weekly_limit(params):
    decide(params)
    out = Path(params["retraining"]["out_dir"])
    out.mkdir(parents=True)
    recent = [{"at": (NOW - timedelta(days=d)).isoformat(), "outcome": "kept"} for d in (2, 3)]
    (out / "history.jsonl").write_text("".join(json.dumps(h) + "\n" for h in recent))
    pipeline = FakePipeline(params)
    report = loop.run(params, PERIOD, runner=pipeline, alert=Alerts(), now=NOW)
    assert report["outcome"] == "deferred" and pipeline.ran == []
    assert any("cooldown" in r for r in report["reasons"]) and any("weekly" in r for r in report["reasons"])
    forced = loop.run(params, PERIOD, force=True, runner=FakePipeline(params), alert=Alerts(), now=NOW)
    assert forced["outcome"] == "deployed"
    assert len(loop.history(out)) == 4      # 2 earlier + deferred + deployed


def test_scoring_runs_only_when_its_module_exists(params, monkeypatch):
    monkeypatch.setattr(loop, "module_exists", lambda name: True)
    decide(params)
    pipeline = FakePipeline(params)
    report = loop.run(params, PERIOD, runner=pipeline, alert=Alerts(), now=NOW)
    assert pipeline.ran[-1] == "nsh_pipeline.scoring.run" and report["outcome"] == "deployed"
    monkeypatch.setattr(loop, "module_exists", lambda name: False)
    assert all(s["step"] != "scoring" for s in loop.plan(PERIOD, loop.retraining_settings({}), "p.yaml"))
    assert loop.module_exists("nsh_pipeline.no_such_package.x") is False


def test_guards_ignore_runs_that_did_not_train():
    settings = loop.retraining_settings({})
    past = [{"at": (NOW - timedelta(days=1)).isoformat(), "outcome": "deferred"}]
    assert loop.guard_reasons(settings, past, NOW) == []


def test_dry_run_and_cli(params, monkeypatch, tmp_path, capsys):
    decide(params)
    planned = loop.run(params, PERIOD, dry_run=True, runner=FakePipeline(params), alert=Alerts(), now=NOW)
    assert planned["outcome"] == "planned" and planned["steps"][0]["cmd"].endswith(
        f"--out-dir {params['retraining']['training_dir']}")
    assert "--through 2025-06" in planned["steps"][0]["cmd"]
    path = tmp_path / "params.yaml"
    import yaml
    path.write_text(yaml.safe_dump(params))
    assert loop.main(["--period", PERIOD, "--params", str(path), "--dry-run"])["outcome"] == "planned"
    assert '"outcome": "planned"' in capsys.readouterr().out
    monkeypatch.setattr(loop, "run", lambda *a, **k: {"period": PERIOD, "outcome": "failed", "reasons": ["x"]})
    with pytest.raises(SystemExit):
        loop.main(["--period", PERIOD, "--params", str(path)])
