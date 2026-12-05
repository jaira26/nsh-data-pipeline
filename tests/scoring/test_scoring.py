"""Denial-risk scoring: every swipe scored, the swipe_risk contract, registry and local models, CLI."""
import json
from datetime import datetime, timezone

import pandas as pd
import pytest

from nsh_pipeline.modeling.artifacts import save_model, utc_now
from nsh_pipeline.modeling.candidates import build_pipeline, features
from nsh_pipeline.modeling.dataset import LABEL_COLUMN
from nsh_pipeline.modeling.features import build_feature_frame, build_training_frame
from nsh_pipeline.preprocess.run import build_tables, load_raw
from nsh_pipeline.registry.backends import LocalRegistry
from nsh_pipeline.registry.bundle import build_bundle
from nsh_pipeline.scoring import run as scoring

AS_OF = "2025-06-15"
STAMP = datetime(2025, 7, 1, 12, 0, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def tables(sample_raw_dir):
    return build_tables(load_raw(sample_raw_dir), AS_OF)


@pytest.fixture(scope="module")
def model(tables):
    train = build_training_frame(tables)
    return build_pipeline("logistic_regression", {}, 42).fit(features(train), train[LABEL_COLUMN].astype(int))


@pytest.fixture
def model_dir(model, tmp_path):
    metadata = {"model_name": "logistic_regression", "params": {}, "cv_metrics": {}, "mlflow_run_id": None,
                "data_version": "sample", "git_sha": "test", "created_at": utc_now()}
    return save_model(model, metadata, tmp_path / "model")


@pytest.fixture
def processed_dir(tables, tmp_path):
    out = tmp_path / "processed"
    out.mkdir()
    for name in ("swipes", "members", "member_benefits", "clients"):
        tables[name].to_parquet(out / f"{name}.parquet", index=False)
    return out


def test_scores_every_scorable_swipe_including_pended(model, tables):
    risk = scoring.score_swipes(model, tables, 0.5, "v1", STAMP)
    assert list(risk.columns) == scoring.OUTPUT_COLUMNS
    expected = build_feature_frame(tables, decided_only=False)["swipe_id"].astype(str)
    assert risk["swipe_id"].tolist() == expected.tolist() and risk["swipe_id"].is_unique
    assert set(build_training_frame(tables)["swipe_id"].astype(str)) <= set(risk["swipe_id"])
    assert risk["risk_score"].between(0, 1).all()
    assert (risk["risk_flag"] == (risk["risk_score"] >= 0.5)).all()
    assert (risk["model_version"] == "v1").all() and (risk["scored_at"] == pd.Timestamp(STAMP)).all()


def test_pended_swipes_are_scored(model, tables):
    """A swipe still Pended has no label (not a training row) but is scored."""
    pended = {**tables, "swipes": tables["swipes"].copy()}
    swipe_id = build_training_frame(tables)["swipe_id"].iloc[0]
    pended["swipes"].loc[pended["swipes"]["swipe_id"] == swipe_id, "status"] = "Pended"
    assert swipe_id not in set(build_training_frame(pended)["swipe_id"])
    assert str(swipe_id) in set(scoring.score_swipes(model, pended, 0.5, "v1")["swipe_id"])


def test_feature_frame_matches_training_rows(tables):
    """Scoring features are the training features: same values for every decided swipe."""
    train = build_training_frame(tables).set_index("swipe_id")
    scored = build_feature_frame(tables, decided_only=False).set_index("swipe_id").loc[train.index]
    pd.testing.assert_frame_equal(scored[train.columns.drop(LABEL_COLUMN)], train.drop(columns=LABEL_COLUMN))


def test_threshold_must_be_a_probability(model, tables):
    for bad in (0, 1, 1.5):
        with pytest.raises(scoring.ScoringError, match="threshold"):
            scoring.score_swipes(model, tables, bad, "v1")


def test_local_model_writes_parquet_and_summary(model_dir, processed_dir, tmp_path):
    out = tmp_path / "scoring"
    summary = scoring.run_scoring({}, processed_dir, out, model_dir=model_dir, threshold=0.3, scored_at=STAMP)
    risk = pd.read_parquet(out / "swipe_risk.parquet")
    assert summary["rows"] == len(risk) > 0 and summary["threshold"] == 0.3
    assert summary["model_version"] == "local:logistic_regression"
    assert summary["flagged"] == int(risk["risk_flag"].sum())
    assert json.loads((out / "swipe_risk.json").read_text())["rows"] == len(risk)


def test_registry_production_model_and_threshold(model_dir, processed_dir, tmp_path):
    reg = LocalRegistry(tmp_path / "registry")
    bundle = build_bundle(tmp_path / "b" / "bundle.tar.gz", model_dir, {"version": "v7"}, {})
    reg.push(bundle, "v7")
    reg.set_production({"version": "v7", "threshold": 0.42})
    params = {"registry": {"backend": "local", "local_dir": str(tmp_path / "registry")},
              "scoring": {"out_dir": str(tmp_path / "scoring")}}
    summary = scoring.run_scoring(params, processed_dir, registry=reg, scored_at=STAMP)
    risk = pd.read_parquet(tmp_path / "scoring" / "swipe_risk.parquet")
    assert summary["model_version"] == "v7" and summary["threshold"] == 0.42
    assert (risk["model_version"] == "v7").all()
    assert (risk["risk_flag"] == (risk["risk_score"] >= 0.42)).all()


def test_no_production_model_fails_clearly(processed_dir, tmp_path):
    reg = LocalRegistry(tmp_path / "empty")
    with pytest.raises(scoring.ScoringError, match="No production model"):
        scoring.run_scoring({}, processed_dir, tmp_path / "out", registry=reg)


def test_cli(model_dir, processed_dir, tmp_path, capsys):
    params = tmp_path / "params.yaml"
    params.write_text("scoring:\n  out_dir: unused\n", encoding="utf-8")
    out = tmp_path / "cli"
    summary = scoring.main(["--params", str(params), "--processed-dir", str(processed_dir), "--out-dir", str(out),
                            "--model-dir", str(model_dir), "--threshold", "0.5"])
    assert (out / "swipe_risk.parquet").exists() and summary["threshold"] == 0.5
    assert json.loads(capsys.readouterr().out)["rows"] == summary["rows"]
