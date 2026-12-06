"""monitoring.denial on generated feed months, the latest-window training split and the stub production model.

The stub model reaches PR-AUC ~0.17 on its test split (positive rate ~0.08): the generated data carries little
signal. The main performance trigger, a PR-AUC drop of more than 0.05 below the model's own test PR-AUC, is sized
for the real model, so these tests scale it to the fixture model (0.03); every other setting is params.yaml.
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
def fixture_params(repo_params, tmp_path_factory):
    params = copy.deepcopy(repo_params)
    params["monitoring"]["denial"].update(max_pr_auc_drop=0.03)
    # never read a real registry/production.json (it exists locally after `dvc repro`): use the stub model's version
    params["registry"]["production_file"] = str(tmp_path_factory.mktemp("registry") / "production.json")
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
        triggers = [r for r in decision["reasons"] if not r.startswith(denial.WARNING_PREFIX)]
        assert decision["retrain"] == bool(triggers) and decision["scenario"] == name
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


def test_covariate_shift_retrains_on_the_severe_feature(decisions):
    decision = decisions["data_shift"]
    assert decision["retrain"] and decision["data_drift"]["psi"]["amount_usd"] >= 0.25
    assert decision["reasons"] == [r for r in decision["reasons"] if r.startswith("Severe drift")]
    assert "amount_usd (PSI" in decision["reasons"][0]
    assert decision["performance"]["pr_auc"] is not None                 # performance alone would not retrain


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
    assert decision["retrain"] is False and decision["reasons"] == [] and "drift-only" in decision["notes"][0]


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


DRIFT_SETTINGS_KEYS = ("psi_warn", "psi_severe", "share_threshold", "min_pr_auc", "max_pr_auc_drop")


def drift_result(psi=None, drifted=(), share=0.0):
    return {"psi": {"amount_usd": 0.0, "tenure_days": 0.0, "service_month": 9.0, **(psi or {})},
            "not_counted": ["service_month"], "drifted_features": list(drifted), "share_drifted": share,
            "n_features": 11, "why": {f: "JS 0.2" for f in drifted}}


NO_PERF = {"pr_auc": None, "baseline_pr_auc": 0.2}


def test_settings_carry_the_new_rule(repo_params):
    settings = repo_params["monitoring"]["denial"]
    assert all(k in settings for k in DRIFT_SETTINGS_KEYS)
    assert (settings["psi_warn"], settings["psi_severe"], settings["share_threshold"]) == (0.10, 0.25, 0.25)
    assert (settings["max_pr_auc_drop"], settings["min_pr_auc"]) == (0.05, 0.10)


@pytest.mark.parametrize("value, retrain, warning", [(0.09, False, False), (0.10, False, True), (0.24, False, True),
                                                     (0.25, True, False), (0.60, True, False)])
def test_psi_warn_and_severe(repo_params, value, retrain, warning):
    reasons, decided = denial.decide(repo_params["monitoring"]["denial"], drift_result({"tenure_days": value}),
                                     NO_PERF)
    assert decided is retrain
    assert any(r.startswith(denial.WARNING_PREFIX) for r in reasons) is warning
    if retrain:
        assert reasons[0].startswith("Severe drift") and "tenure_days (PSI" in reasons[0]


def test_calendar_features_never_trigger_psi_rules(repo_params):
    reasons, decided = denial.decide(repo_params["monitoring"]["denial"], drift_result(), NO_PERF)
    assert (reasons, decided) == ([], False)                     # service_month PSI 9.0 is not counted


def test_share_threshold_is_inclusive(repo_params):
    settings = repo_params["monitoring"]["denial"]
    reasons, decided = denial.decide(settings, drift_result(drifted=["a", "b", "c"], share=0.25), NO_PERF)
    assert decided and "share 25% >= 25%" in reasons[0]
    assert denial.decide(settings, drift_result(drifted=["a", "b"], share=0.18), NO_PERF) == ([], False)


def test_relative_drop_is_the_main_performance_trigger(repo_params):
    settings = repo_params["monitoring"]["denial"]
    reasons, decided = denial.decide(settings, drift_result(), {"pr_auc": 0.16, "baseline_pr_auc": 0.24})
    assert decided and reasons[0].startswith("PR-AUC fell 0.08")
    assert denial.decide(settings, drift_result(), {"pr_auc": 0.19, "baseline_pr_auc": 0.22}) == ([], False)


def test_absolute_floor_is_a_safety_minimum(repo_params):
    settings = repo_params["monitoring"]["denial"]
    reasons, decided = denial.decide(settings, drift_result(), {"pr_auc": 0.09, "baseline_pr_auc": 0.12})
    assert decided and reasons[0].startswith("PR-AUC 0.09 is below the safety minimum 0.10")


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


@pytest.fixture
def broken_stream(denial_data, tmp_path):
    """A copy of the feed whose month can be broken one column at a time."""
    import shutil
    stream = tmp_path / "stream"
    shutil.copytree(denial_data["stream"], stream)

    def drop(table, column, months=(PERIOD,)):
        for month in months:
            path = stream / month / f"{table}.parquet"
            pd.read_parquet(path).drop(columns=[column]).to_parquet(path, index=False)
        return {**denial_data, "stream": stream}
    return drop


def read_decision(out):
    return json.loads((out / PERIOD / "decision.json").read_text(encoding="utf-8"))


def test_a_missing_feature_column_is_a_schema_error(fixture_params, broken_stream, tmp_path):
    data = broken_stream("clients", "state")                    # snapshot table: gone from the month's data
    out = tmp_path / "out"
    with pytest.raises(denial.DenialSchemaError) as caught:
        denial.run_denial_monitoring(fixture_params, PERIOD, "baseline", out, stream_dir=data["stream"],
                                     training_dir=data["training"], model_dir=data["model"])
    assert caught.value.missing == ["state"]
    decision = read_decision(out)
    assert decision == caught.value.decision
    assert decision["status"] == "schema_error" and decision["decision_type"] == "schema_error"
    assert decision["retrain"] is False and decision["schema_error"]["missing_columns"] == ["state"]
    assert len(decision["reasons"]) == 1 and "Schema error in the 2025-05 feed" in decision["reasons"][0]
    assert "state" in decision["reasons"][0] and "retrain is false" in decision["reasons"][0]
    assert set(PR36_KEYS) <= set(decision) and decision["performance"]["labels_available"] == 0
    assert decision["schema_error"]["expected_features"] == FEATURE_COLUMNS


def test_a_feature_dropped_from_the_month_only_is_a_schema_error(fixture_params, broken_stream, tmp_path):
    data = broken_stream("swipes", "service_category")          # earlier months still have it: null in May
    out = tmp_path / "out"
    with pytest.raises(denial.DenialSchemaError):
        denial.run_denial_monitoring(fixture_params, PERIOD, "data_shift", out, stream_dir=data["stream"],
                                     training_dir=data["training"], model_dir=data["model"])
    decision = read_decision(out)
    assert decision["status"] == "schema_error" and decision["retrain"] is False
    assert decision["schema_error"]["empty_columns"] == ["service_category"]
    assert "service_category" in decision["reasons"][0]


def test_cli_exits_2_on_a_schema_error_and_still_writes_the_decision(fixture_params, broken_stream, tmp_path):
    data = broken_stream("clients", "state")
    out = tmp_path / "out"
    code = denial.main(["--period", PERIOD, "--stream-dir", str(data["stream"]), "--training-dir",
                        str(data["training"]), "--model-dir", str(data["model"]), "--out-dir", str(out)])
    assert code == 2
    decision = read_decision(out)
    assert decision["status"] == "schema_error" and decision["retrain"] is False
