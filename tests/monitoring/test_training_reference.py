"""Data drift against the training window (decision 131): where the window comes from, and gradual drift that a
rolling comparison misses but the training-reference comparison catches."""
import copy
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from nsh_pipeline.monitoring import run as monitoring_run
from nsh_pipeline.monitoring.reference import TrainingWindowError, clip_to_period, llm_reference_window


def params_with(repo_params, **monitoring):
    params = copy.deepcopy(repo_params)
    params["monitoring"].update(monitoring)
    params["monitoring"]["llm"]["model_card"] = None
    return params


# ---- where the window comes from ------------------------------------------------------------------------------------
def test_params_fallback(repo_params):
    window = llm_reference_window(params_with(repo_params))
    assert window == {"start": None, "end": "2025-02-28", "source": "params.yaml monitoring.reference_through"}
    started = llm_reference_window(params_with(repo_params, reference_start="2024-09", reference_through="2025-01-15"))
    assert (started["start"], started["end"]) == ("2024-09-01", "2025-01-15")


def test_the_model_card_wins(repo_params, tmp_path):
    card = tmp_path / "model_card.json"
    card.write_text(json.dumps({"train_window": {"start": "2024-08", "end": "2025-03"}}), encoding="utf-8")
    window = llm_reference_window(params_with(repo_params), model_card=card)
    assert (window["start"], window["end"]) == ("2024-08-01", "2025-03-31") and "model card" in window["source"]
    card.write_text(json.dumps({"trained_through": "2025-01-20"}), encoding="utf-8")
    assert llm_reference_window(params_with(repo_params), model_card=card)["end"] == "2025-01-20"


def test_the_card_named_in_params_is_used_when_it_exists(repo_params, tmp_path):
    card = tmp_path / "card.json"
    params = params_with(repo_params)
    params["monitoring"]["llm"]["model_card"] = str(card)
    assert "params.yaml" in llm_reference_window(params)["source"]               # not there yet: params fallback
    card.write_text(json.dumps({"trained_through": "2024-12"}), encoding="utf-8")
    assert llm_reference_window(params)["end"] == "2024-12-31"


def test_bad_or_missing_windows_are_errors(repo_params, tmp_path):
    with pytest.raises(TrainingWindowError, match="does not exist"):
        llm_reference_window(params_with(repo_params), model_card=tmp_path / "none.json")
    card = tmp_path / "card.json"
    card.write_text(json.dumps({"data_version": "data-v2.0"}), encoding="utf-8")
    with pytest.raises(TrainingWindowError, match="train_window"):
        llm_reference_window(params_with(repo_params), model_card=card)
    with pytest.raises(TrainingWindowError, match="reference_through"):
        llm_reference_window(params_with(repo_params, reference_through=None))


def test_the_monitored_month_is_never_its_own_reference():
    window = {"start": None, "end": "2025-02-28", "source": "x"}
    assert clip_to_period(window, "2025-05") == {**window, "clipped": False}
    assert clip_to_period(window, "2025-02")["end"] == "2025-01-31"


# ---- gradual drift --------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def gradual_warehouse():
    """12 months of swipes; each month amounts rise 1.5 USD (sd 30) and Dental gains 1.5 points."""
    rng = np.random.default_rng(8)
    frames = []
    for k, period in enumerate(pd.period_range("2024-07", "2025-06", freq="M")):
        n, dental = 250, 0.10 + 0.015 * k
        other = (1 - dental) / 3
        frames.append(pd.DataFrame({
            "service_date": [period.start_time.date() + pd.Timedelta(days=int(d)) for d in rng.integers(0, 28, n)],
            "amount_usd": rng.normal(100 + 1.5 * k, 30, n),
            "service_category": rng.choice(["Dental", "Medical", "Vision", "Drugs & Medicine"], n,
                                           p=[dental, other, other, other]),
            "status": rng.choice(["Approved", "Denied", "Partial"], n, p=[0.8, 0.15, 0.05]),
            "is_debit_card": rng.random(n) < 0.7,
            "needs_substantiation": rng.random(n) < 0.2,
        }))
    swipes = pd.concat(frames, ignore_index=True)
    con = duckdb.connect(":memory:")
    con.register("swipes_frame", swipes)
    con.execute("CREATE TABLE swipes_view AS SELECT * FROM swipes_frame")
    yield con
    con.close()


def test_gradual_drift_is_caught_by_the_training_reference_only(gradual_warehouse, repo_params, layer, monkeypatch):
    monkeypatch.setattr(monitoring_run, "drift_report", lambda *a, **k: {"evidently_report": "stub"})
    params = params_with(repo_params, reference_through="2024-09")                # trained on Jul-Sep 2024
    window = llm_reference_window(params)
    results = {}
    for period in [str(p) for p in pd.period_range("2024-10", "2025-06", freq="M")]:
        block = monitoring_run.data_drift_check(params, gradual_warehouse, layer, period, {}, Path("."), window)
        results[period] = (block["drifted"], block["rolling"]["drifted"])
    assert not any(rolling for _, rolling in results.values())                    # month on month: always quiet
    assert results["2024-10"][0] is False and results["2024-11"][0] is False      # early: close to training
    assert all(results[p][0] for p in ("2025-02", "2025-03", "2025-04", "2025-05", "2025-06"))


def test_the_decision_reports_both_comparisons(gradual_warehouse, repo_params, layer, monkeypatch):
    monkeypatch.setattr(monitoring_run, "drift_report", lambda *a, **k: {"evidently_report": "stub"})
    params = params_with(repo_params, reference_through="2024-09")
    block = monitoring_run.data_drift_check(params, gradual_warehouse, layer, "2025-05", {}, Path("."),
                                            llm_reference_window(params))
    assert block["reference"]["end"] == "2024-09-30" and block["rows"]["swipes_view"]["training"] == 750
    assert block["rolling"]["reference_months"] == 3 and block["rows"]["swipes_view"]["rolling"] == 750
    assert set(block["rolling"]["tests"]) == set(block["tests"])
    reasons = monitoring_run.decide(params, {"drop_points": 0, "plan_drop_points": 0}, block,
                                    {"drifted": False}, {"drifted": False})
    assert reasons == [r for r in reasons if r.startswith("Data drift vs the training data (through 2024-09-30)")]
    assert len(reasons) == 1
