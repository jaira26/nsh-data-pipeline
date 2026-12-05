"""monitoring.run end to end on the generated warehouse: one decision per scenario, and the retrain rules."""
import json

import pytest

from nsh_pipeline.monitoring import evidently_report
from nsh_pipeline.monitoring import run as monitoring_run
from nsh_pipeline.monitoring.schema import LLM_DECISION_FIELDS
from tests.monitoring.conftest import PERIOD


@pytest.fixture
def monitor(repo_params, monitoring_data, layer, tmp_path):
    def _monitor(scenario="baseline", period=PERIOD, params=None, **kwargs):
        return monitoring_run.run_monitoring(params or repo_params, period, scenario, tmp_path / scenario,
                                             warehouse_path=monitoring_data["warehouse"],
                                             questions_path=monitoring_data["questions"], layer=layer, **kwargs)
    return _monitor


@pytest.fixture(scope="module")
def decisions(repo_params, monitoring_data, layer, tmp_path_factory):
    out = tmp_path_factory.mktemp("decisions")
    return {name: monitoring_run.run_monitoring(repo_params, PERIOD, name, out / name,
                                                warehouse_path=monitoring_data["warehouse"],
                                                questions_path=monitoring_data["questions"], layer=layer)
            for name in ("baseline", "data_shift", "schema_change", "question_drift")}


def test_every_decision_follows_the_contract(decisions):
    for name, decision in decisions.items():
        assert set(LLM_DECISION_FIELDS) <= set(decision) and decision["scenario"] == name
        assert decision["status"] == "ok" and decision["retrain"] == bool(decision["reasons"])
        assert "evidently_report" in decision["data_drift"] and "report" not in decision["data_drift"]
        assert decision["model"] == "fake" and decision["model_digest"] == "fake-offline"


def test_baseline_does_not_retrain(decisions):
    decision = decisions["baseline"]
    assert decision["retrain"] is False and decision["reasons"] == []
    assert decision["accuracy"]["drop_points"] == 0 and decision["accuracy"]["current"] == 1.0
    assert not decision["data_drift"]["drifted"] and decision["data_drift"]["n_columns"] == 5
    assert not decision["schema_drift"]["drifted"] and not decision["question_drift"]["drifted"]
    assert decision["data_drift"]["evidently_report"].endswith("2025-05/evidently_data_drift.html")
    assert decision["data_drift"]["reference"]["end"] == "2025-02-28"            # params fallback (no model card)
    assert decision["data_drift"]["rolling"]["n_columns"] == 5 and not decision["data_drift"]["rolling"]["drifted"]


@pytest.mark.parametrize("period", ["2024-12", "2025-02", "2025-04"])
def test_baseline_months_do_not_retrain(monitor, period):
    assert monitor("baseline", period)["retrain"] is False


def test_data_shift_retrains_on_data_drift_only(decisions):
    decision = decisions["data_shift"]
    drift = decision["data_drift"]
    assert decision["retrain"] and drift["drifted"] and drift["share_drifted"] > 0.30
    assert {"swipes_view.amount_usd", "swipes_view.service_category"} <= set(drift["drifted_columns"])
    assert len(decision["reasons"]) == 1 and decision["reasons"][0].startswith("Data drift")
    assert decision["accuracy"]["drop_points"] == 0                       # the data moved, the model did not


def test_schema_change_retrains_on_schema_drift_and_accuracy_decay(decisions):
    decision = decisions["schema_change"]
    assert decision["schema_drift"]["drifted"] and decision["scenario_changes"]
    assert decision["accuracy"]["drop_points"] > 5 and decision["accuracy"]["baseline"] == 1.0
    assert decision["accuracy"]["plan_drop_points"] == 0                  # the model still meant the right thing
    reasons = " ".join(decision["reasons"])
    assert "Schema drift" in reasons and "Execution accuracy fell" in reasons
    notes = " ".join(decision["data_drift"]["notes"])
    assert "service_category" in notes                                    # renamed column is not drift-tested


def test_question_drift_retrains_on_question_drift(decisions):
    decision = decisions["question_drift"]
    drift = decision["question_drift"]
    assert decision["retrain"] and drift["drifted"]
    assert drift["uncovered_share"] > 0.10 and drift["js_distance"] > 0.20
    assert [r.split(":")[0] for r in decision["reasons"]] == ["Question drift"]


def test_decision_json_is_written(monitor, tmp_path):
    decision = monitor("baseline")
    written = json.loads((tmp_path / "baseline" / PERIOD / "decision.json").read_text(encoding="utf-8"))
    assert written["retrain"] == decision["retrain"] and written["period"] == PERIOD


def test_evidently_failure_leaves_the_decision_to_scipy(monitor, monkeypatch):
    def broken():
        raise RuntimeError("report engine down")
    monkeypatch.setattr(evidently_report, "_import_evidently", broken)
    decision = monitor("data_shift")
    assert decision["data_drift"]["evidently_report"] == "unavailable"
    assert decision["data_drift"]["evidently_reason"] == "RuntimeError: report engine down"
    assert decision["retrain"] and decision["reasons"][0].startswith("Data drift")


def test_a_month_without_data_is_not_judged(monitor):
    decision = monitor("baseline", period="2023-01")
    drift = decision["data_drift"]
    assert drift["share_drifted"] is None and not drift["drifted"]
    assert any("too few rows" in note for note in drift["notes"])
    assert drift["evidently_report"] == "unavailable" and decision["retrain"] is False


def test_accuracy_against_a_baseline_eval_json(monitor, tmp_path):
    baseline = tmp_path / "eval.json"
    baseline.write_text(json.dumps({"split": "validation", "execution_accuracy": 1.0, "plan_accuracy": 1.0}),
                        encoding="utf-8")
    decision = monitor("schema_change", baseline=baseline)
    assert decision["accuracy"]["baseline_source"] == str(baseline) and decision["accuracy"]["drop_points"] > 5


def test_a_question_log_replaces_the_sample(monitor, tmp_path):
    log = tmp_path / "questions.jsonl"
    rows = [{"question": "How many shield rules fired?"}] * 8 + [{"question": "How many card swipes were denied?"}] * 2
    log.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    decision = monitor("baseline", questions_log=log)
    assert decision["question_drift"]["n_questions"] == 10 and decision["question_drift"]["uncovered_share"] == 0.8
    assert decision["retrain"] and decision["question_drift"]["source"] == str(log)


def test_thresholds_come_from_params(monitor, repo_params):
    import copy
    lenient = copy.deepcopy(repo_params)
    lenient["monitoring"]["llm"]["data_drift"]["max_share_drifted"] = 0.9
    assert monitor("data_shift", params=lenient)["retrain"] is False
    no_schema = copy.deepcopy(repo_params)
    no_schema["monitoring"]["llm"]["schema_drift_retrains"] = False
    reasons = monitor("schema_change", params=no_schema)["reasons"]
    assert reasons and not any(r.startswith("Schema drift") for r in reasons)


def test_cli_exit_codes(monitoring_data, tmp_path):
    common = ["--period", PERIOD, "--questions", str(monitoring_data["questions"]), "--out-dir", str(tmp_path)]
    assert monitoring_run.main(common + ["--warehouse", str(monitoring_data["warehouse"]),
                                         "--scenario", "question_drift"]) == 0
    assert monitoring_run.main(common + ["--warehouse", str(tmp_path / "none.duckdb")]) == 2
    assert monitoring_run.main(["--period", "2025-13", "--warehouse", str(monitoring_data["warehouse"]),
                                "--questions", str(monitoring_data["questions"]), "--out-dir", str(tmp_path)]) == 2
