"""Both decision.json contracts, the monitoring CLIs, scenarios in params and the JSON examples."""
import json
from pathlib import Path

import pytest

from nsh_pipeline.config import load_params
from nsh_pipeline.monitoring import denial, run
from nsh_pipeline.monitoring.schema import (
    DENIAL_DECISION_FIELDS,
    DENIAL_DRIFT_FIELDS,
    DENIAL_PERFORMANCE_FIELDS,
    LLM_DECISION_FIELDS,
    check_period,
)

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "docs" / "examples"
SCENARIOS = {"baseline", "data_shift", "schema_change", "question_drift", "late_labels", "concept_drift"}
# keys the reverted PR #36 retraining trigger read from the denial decision; Kalpan's retraining.run reads them
PR36_KEYS = {"period", "model_version", "retrain", "reasons"}


@pytest.fixture(scope="module")
def repo_params():
    return load_params(ROOT / "params.yaml")


def test_params_define_every_scenario_and_threshold_section(repo_params):
    assert set(repo_params["stream"]["scenarios"]) == SCENARIOS
    assert repo_params["stream"]["scenario"] == "baseline"
    assert repo_params["monitoring"]["denial"]["min_labels"] > 0
    assert repo_params["monitoring"]["llm"]["max_accuracy_drop_points"] == 5


def test_llm_cli_writes_decision(tmp_path, monitoring_data):
    assert run.main(["--period", "2025-05", "--out-dir", str(tmp_path), "--warehouse",
                     str(monitoring_data["warehouse"]), "--questions", str(monitoring_data["questions"])]) == 0
    decision = json.loads((tmp_path / "2025-05" / "decision.json").read_text(encoding="utf-8"))
    assert set(LLM_DECISION_FIELDS) <= set(decision)
    assert set(decision["accuracy"]) >= {"current", "baseline", "drop_points"}
    assert decision["retrain"] is False and decision["scenario"] == "baseline"


def test_denial_cli_writes_decision_with_pr36_keys(tmp_path, denial_data):
    assert denial.main(["--period", "2025-05", "--scenario", "late_labels", "--out-dir", str(tmp_path),
                        "--stream-dir", str(denial_data["stream"]), "--training-dir", str(denial_data["training"]),
                        "--model-dir", str(denial_data["model"])]) == 0
    decision = json.loads((tmp_path / "2025-05" / "decision.json").read_text(encoding="utf-8"))
    assert set(DENIAL_DECISION_FIELDS) <= set(decision) and PR36_KEYS <= set(decision)
    assert set(DENIAL_DRIFT_FIELDS) <= set(decision["data_drift"])
    assert set(DENIAL_PERFORMANCE_FIELDS) <= set(decision["performance"])
    assert isinstance(decision["performance"]["labels_available"], int)
    assert decision["scenario"] == "late_labels"


def test_default_paths_follow_the_interface(repo_params):
    assert repo_params["monitoring"]["out_dir"] == "reports/monitoring"
    assert repo_params["monitoring"]["denial"]["out_dir"] == "reports/monitoring/denial"


@pytest.mark.parametrize("module", [run.run_monitoring, denial.run_denial_monitoring])
def test_unknown_scenario_is_refused(module, repo_params, tmp_path):
    with pytest.raises(ValueError, match="unknown scenario"):
        module(repo_params, "2025-05", "meteor_strike", tmp_path)


@pytest.mark.parametrize("period", ["2025-5", "2025-13", "25-05", "2025/05"])
def test_bad_periods_are_refused(period):
    with pytest.raises(ValueError):
        check_period(period)


def test_decision_examples_match_the_contracts():
    llm = json.loads((EXAMPLES / "decision_llm.json").read_text(encoding="utf-8"))
    den = json.loads((EXAMPLES / "decision_denial.json").read_text(encoding="utf-8"))
    assert set(LLM_DECISION_FIELDS) <= set(llm)
    assert set(DENIAL_DECISION_FIELDS) <= set(den) and PR36_KEYS <= set(den)
    assert set(DENIAL_DRIFT_FIELDS) <= set(den["data_drift"])
    assert set(DENIAL_PERFORMANCE_FIELDS) <= set(den["performance"])
    for decision in (llm, den):
        assert decision["retrain"] == bool(decision["reasons"])  # reasons explain every retrain, and only those
