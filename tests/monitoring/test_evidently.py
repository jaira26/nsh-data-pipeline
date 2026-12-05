"""The Evidently report: a tiny real report (so CI catches a broken import or run), the feature-checked pandas
shim (decision 109), telemetry off, and "unavailable" + reason when Evidently fails."""
import logging
import os

import numpy as np
import pandas as pd
import pandas.core.dtypes.common as pandas_common

from nsh_pipeline.monitoring import evidently_report
from nsh_pipeline.monitoring.evidently_report import UNAVAILABLE, drift_report, install_pandas_shim


def tiny_frames():
    rng = np.random.default_rng(3)
    reference = pd.DataFrame({"amount": rng.normal(100, 10, 40), "category": rng.choice(["a", "b"], 40)})
    current = pd.DataFrame({"amount": rng.normal(300, 10, 20), "category": rng.choice(["a", "b"], 20)})
    return reference, current


def test_a_tiny_report_builds(tmp_path):
    reference, current = tiny_frames()
    info = drift_report(reference, current, numeric=["amount"], categorical=["category"],
                        path=tmp_path / "drift.html")
    assert "evidently_reason" not in info, info.get("evidently_reason")
    assert info["evidently_report"].endswith("drift.html") and (tmp_path / "drift.html").stat().st_size > 1000
    assert "amount" in info["evidently_drifted_columns"]
    assert 0 < info["evidently_share_drifted"] <= 1


def test_telemetry_is_off_after_a_report(tmp_path, monkeypatch):
    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    monkeypatch.delenv("EVIDENTLY_DISABLE_TELEMETRY", raising=False)
    reference, current = tiny_frames()
    drift_report(reference, current, numeric=["amount"], categorical=["category"], path=tmp_path / "r.html")
    assert os.environ["DO_NOT_TRACK"] == "1" and os.environ["EVIDENTLY_DISABLE_TELEMETRY"] == "1"


def test_shim_is_only_installed_when_the_attribute_is_missing(monkeypatch):
    original = object()
    monkeypatch.setattr(pandas_common, "infer_dtype_from_object", original, raising=False)
    assert install_pandas_shim() is False and pandas_common.infer_dtype_from_object is original
    monkeypatch.delattr(pandas_common, "infer_dtype_from_object")
    assert install_pandas_shim() is True
    assert pandas_common.infer_dtype_from_object("float64") is np.float64


def test_a_failing_evidently_is_unavailable_with_a_reason(tmp_path, monkeypatch, caplog):
    def broken():
        raise ImportError("evidently could not be imported")
    monkeypatch.setattr(evidently_report, "_import_evidently", broken)
    reference, current = tiny_frames()
    with caplog.at_level(logging.WARNING, logger="nsh_pipeline.monitoring.evidently_report"):
        info = drift_report(reference, current, numeric=["amount"], categorical=["category"],
                            path=tmp_path / "r.html")
    assert info == {"evidently_report": UNAVAILABLE,
                    "evidently_reason": "ImportError: evidently could not be imported"}
    assert "unavailable" in caplog.text and not (tmp_path / "r.html").exists()


def test_a_run_time_failure_is_caught_too(tmp_path):
    reference, current = tiny_frames()
    info = drift_report(reference, current, numeric=["missing_column"], categorical=[], path=tmp_path / "r.html")
    assert info["evidently_report"] == UNAVAILABLE and "KeyError" in info["evidently_reason"]
