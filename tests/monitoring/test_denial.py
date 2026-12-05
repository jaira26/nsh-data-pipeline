"""monitoring.denial on generated feed months, the latest-window training split and the stub production model.

The stub model reaches PR-AUC ~0.17 on its test split (positive rate ~0.08): the generated data carries little
signal. The production floor (min_pr_auc 0.20) and drop (0.05) are absolute numbers for the real model, so these
tests scale the two performance thresholds to the fixture model (0.10 and 0.03); every other setting is params.yaml.
"""
import copy
import json

import numpy as np
import pandas as pd
import pytest

from nsh_pipeline.modeling.dataset import FEATURE_COLUMNS
from nsh_pipeline.monitoring import denial, evidently_report
from nsh_pipeline.monitoring.schema import DENIAL_DECISION_FIELDS, DENIAL_DRIFT_FIELDS, DENIAL_PERFORMANCE_FIELDS

PERIOD = "2025-05"
PR36_KEYS = {"period", "model_version", "retrain", "reasons"}


@pytest.fixture(scope="module")
def fixture_params(repo_params):
    params = copy.deepcopy(repo_params)
    params["monitoring"]["denial"].update(min_pr_auc=0.10, max_pr_auc_drop=0.03)
    return params


def run(params, data, out, scenario="baseline", period=PERIOD, **kwargs):
    return denial.run_denial_monitoring(params, period, scenario, out / scenario, stream_dir=data["stream"],
                                        training_dir=data["training"], model_dir=data["model"], **kwargs)


@pytest.fixture(scope="module")
def decisions(fixture_params, denial_data, tmp_path_factory):
    out = tmp_path_factory.mktemp("denial_decisions")
    return {name: run(fixture_params, denial_data, out, name)
            for name in ("baseline", "data_shift", "late_labels", "concept_drift")}


def test_decisions_keep_the_contract_and_the_pr36_keys(decisions):
    for name, decision in decisions.items():
        assert set(DENIAL_DECISION_FIELDS) <= set(decision) and PR36_KEYS <= set(decision)
        assert set(DENIAL_DRIFT_FIELDS) <= set(decision["data_drift"])
        assert set(DENIAL_PERFORMANCE_FIELDS) <= set(decision["performance"])
        assert type(decision["performance"]["labels_available"]) is int
        assert decision["retrain"] == bool(decision["reasons"]) and decision["scenario"] == name
        assert decision["model_version"].startswith("logistic_regression@")
        assert "evidently_report" in decision["data_drift"]


def test_baseline_stays_quiet(decisions):
    decision = decisions["baseline"]
    assert decision["decision_type"] == "full" and decision["retrain"] is False and decision["reasons"] == []
    assert decision["data_drift"]["drifted_features"] == []
    perf = decision["performance"]
    assert perf["labels_available"] >= 500 and perf["pr_auc"] >= perf["baseline_pr_auc"] - 0.03
    assert decision["data_drift"]["evidently_report"].endswith("2025-05/evidently_data_drift.html")


def test_covariate_shift_flags_exactly_the_shifted_features(decisions):
    drift = decisions["data_shift"]["data_drift"]
    assert sorted(drift["drifted_features"]) == ["amount_usd", "service_category"]
    assert drift["psi"]["amount_usd"] > 0.2 and drift["categorical"]["service_category"]["js_distance"] > 0.1
    assert drift["share_drifted"] == round(2 / 11, 4)                    # service_month is not counted
    assert decisions["data_shift"]["retrain"] is False                   # 2 of 11 is under max_share_drifted 0.25


def test_concept_drift_flags_a_performance_drop(decisions):
    decision = decisions["concept_drift"]
    perf = decision["performance"]
    assert decision["decision_type"] == "full" and decision["data_drift"]["drifted_features"] == []
    assert perf["baseline_pr_auc"] - perf["pr_auc"] > 0.03 and decision["retrain"]
    assert decision["reasons"][0].startswith("PR-AUC fell")


def test_missing_labels_give_a_drift_only_decision(decisions):
    decision = decisions["late_labels"]
    perf = decision["performance"]
    assert decision["decision_type"] == "drift_only" and 0 < perf["labels_available"] < 500
    assert perf["labels_available"] < decisions["baseline"]["performance"]["labels_available"] * 0.6
    assert all(perf[k] is None for k in ("pr_auc", "recall", "precision", "f1"))
    assert decision["retrain"] is False and "drift-only" in decision["notes"][0]


def test_only_labels_available_by_as_of_are_counted(denial_data):
    frame = denial.month_frame(denial_data["stream"], PERIOD, performance_months=2, scenario={}, seed=42)
    labels = pd.concat([pd.read_parquet(denial_data["stream"] / p / "labels.parquet") for p in ("2025-04", "2025-05")])
    arrived = labels[labels["label_available_date"] <= pd.Timestamp("2025-05-31", tz="UTC")]
    labelled = frame[frame["denied"].notna()]
    assert set(labelled["swipe_id"]) <= set(arrived["swipe_id"])
    may_labelled = frame[frame["in_month"] & frame["denied"].notna()]
    assert (may_labelled["service_date"] <= pd.Timestamp("2025-05-01 23:59:59", tz="UTC")).all()  # 30-day delay
    assert frame["in_month"].sum() > 0 and set(FEATURE_COLUMNS) <= set(frame.columns)


def test_a_month_without_enough_labels_is_drift_only_by_min_labels(fixture_params, denial_data, tmp_path):
    strict = copy.deepcopy(fixture_params)
    strict["monitoring"]["denial"]["min_labels"] = 10_000
    decision = run(strict, denial_data, tmp_path)
    assert decision["decision_type"] == "drift_only" and decision["performance"]["pr_auc"] is None


def test_evidently_failure_does_not_change_the_decision(fixture_params, denial_data, tmp_path, monkeypatch):
    def broken():
        raise ImportError("no evidently here")
    monkeypatch.setattr(evidently_report, "_import_evidently", broken)
    decision = run(fixture_params, denial_data, tmp_path, "data_shift")
    assert decision["data_drift"]["evidently_report"] == "unavailable"
    assert decision["data_drift"]["evidently_reason"] == "ImportError: no evidently here"
    assert sorted(decision["data_drift"]["drifted_features"]) == ["amount_usd", "service_category"]


def test_model_version_from_the_registry_pointer_or_the_flag(fixture_params, denial_data, tmp_path):
    pointer = tmp_path / "production.json"
    pointer.write_text(json.dumps({"version": "v20250601-000000-abc1234"}), encoding="utf-8")
    params = copy.deepcopy(fixture_params)
    params["registry"]["production_file"] = str(pointer)
    assert run(params, denial_data, tmp_path)["model_version"] == "v20250601-000000-abc1234"
    assert run(params, denial_data, tmp_path, model_version_override="v-flag")["model_version"] == "v-flag"


def test_more_drifted_features_retrain(fixture_params):
    drift = {"share_drifted": 4 / 11, "drifted_features": ["a", "b", "c", "d"], "n_features": 11,
             "why": {k: "PSI 0.3" for k in "abcd"}}
    perf = {"pr_auc": None, "baseline_pr_auc": 0.2}
    reasons = denial.decide(fixture_params["monitoring"]["denial"], drift, perf)
    assert reasons == ["4 of 11 features drifted from the training split: a (PSI 0.3), b (PSI 0.3), c (PSI 0.3), "
                       "d (PSI 0.3)."]


def test_pr_auc_below_the_floor_retrains(repo_params):
    perf = {"pr_auc": 0.15, "baseline_pr_auc": 0.18}
    drift = {"share_drifted": 0.0}
    reasons = denial.decide(repo_params["monitoring"]["denial"], drift, perf)
    assert reasons and reasons[0].startswith("PR-AUC 0.15 is below the minimum 0.20")


def test_scenario_helpers():
    labels = pd.DataFrame({"swipe_id": list("abcdefghij"), "denied": [1.0] * 10,
                           "label_available_date": pd.Timestamp("2025-05-01", tz="UTC")})
    late = denial.delay_labels(labels, 0.6, 45, seed=1)
    moved = (late["label_available_date"] > labels["label_available_date"]).sum()
    assert 2 <= moved <= 9 and (late["label_available_date"] - labels["label_available_date"]).max().days == 45
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"service_category": ["Dental"] * 200 + ["Medical"] * 600,
                          "denied": np.r_[rng.random(200) < 0.4, rng.random(600) < 0.05].astype(float)})
    flipped = denial.flip_concept(frame, "Dental", seed=2)
    assert flipped.loc[:199, "denied"].mean() < 0.1 and flipped.loc[200:, "denied"].mean() > 0.25


def test_cli(fixture_params, denial_data, tmp_path):
    common = ["--period", PERIOD, "--stream-dir", str(denial_data["stream"]), "--training-dir",
              str(denial_data["training"]), "--model-dir", str(denial_data["model"]), "--out-dir", str(tmp_path)]
    assert denial.main(common + ["--scenario", "late_labels"]) == 0
    written = json.loads((tmp_path / PERIOD / "decision.json").read_text(encoding="utf-8"))
    assert written["decision_type"] == "drift_only"
    assert denial.main(["--period", "2023-01"] + common[2:]) == 2                # no feed month
    assert denial.main(common[:-4] + ["--model-dir", str(tmp_path / "none"), "--out-dir", str(tmp_path)]) == 2
