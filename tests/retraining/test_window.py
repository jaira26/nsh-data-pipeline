import json
import sys

import pandas as pd
import pytest

from nsh_pipeline.modeling.dataset import DATASET_CARD, SPLITS, load_split, split_path
from nsh_pipeline.retraining import window
from tests.retraining.conftest import PERIOD, TRAINING_SAMPLE_DIR, sample_window


def test_resolve_period_picks_the_newest_feed_month(tmp_path):
    for name in ("2025-07", "2025-09", "2025-08", "notes", "2025-13"):
        (tmp_path / name).mkdir()
    assert window.feed_periods(tmp_path) == ["2025-07", "2025-08", "2025-09"]
    assert window.resolve_period("latest", tmp_path) == "2025-09"
    assert window.resolve_period("2025-07", tmp_path) == "2025-07"
    with pytest.raises(ValueError, match="YYYY-MM"):
        window.resolve_period("July", tmp_path)
    with pytest.raises(window.WindowError, match="No feed periods"):
        window.resolve_period("latest", tmp_path / "missing")


def test_period_end():
    assert window.period_end("2025-02") == pd.Timestamp("2025-02-28")
    assert window.period_end("2024-02") == pd.Timestamp("2024-02-29")


def test_builder_returning_dataframes_is_written_in_the_splits_format(tmp_path):
    out = window.build_window(PERIOD, tmp_path / "w", builder=sample_window)
    for name in SPLITS:
        assert len(load_split(name, out)) == len(load_split(name, TRAINING_SAMPLE_DIR))
    assert json.loads((out / DATASET_CARD).read_text())["data_version"] == f"stream-through-{PERIOD}"


def test_builder_returning_a_folder_is_copied(tmp_path):
    out = window.build_window(PERIOD, tmp_path / "w", builder=lambda period: TRAINING_SAMPLE_DIR)
    assert split_path("train", out).exists() and (out / DATASET_CARD).exists()


def test_only_accepted_keyword_arguments_are_passed(tmp_path):
    seen = {}

    def builder(through_period, out_dir, stream_dir):
        seen.update(period=through_period, out_dir=out_dir, stream_dir=stream_dir)
        window.materialize(sample_window(through_period), out_dir, through_period)
        return out_dir

    window.build_window(PERIOD, tmp_path / "w", params={"x": 1}, stream_dir=tmp_path / "s", builder=builder)
    assert seen == {"period": PERIOD, "out_dir": tmp_path / "w", "stream_dir": tmp_path / "s"}


def test_rows_after_the_period_are_rejected(tmp_path):
    with pytest.raises(window.WindowError, match="after 2025-01"):
        window.build_window("2025-01", tmp_path / "w", builder=sample_window)


def test_contract_violations_are_rejected(tmp_path):
    splits = sample_window(PERIOD)
    with pytest.raises(window.WindowError, match="no 'test' split"):
        window.materialize({k: v for k, v in splits.items() if k != "test"}, tmp_path / "a", PERIOD)
    with pytest.raises(window.WindowError, match="missing training columns"):
        window.materialize({**splits, "train": splits["train"].drop(columns=["amount_usd"])}, tmp_path / "b", PERIOD)
    with pytest.raises(window.WindowError, match="empty"):
        window.materialize({**splits, "validation": splits["validation"].head(0)}, tmp_path / "c", PERIOD)
    one_class = splits["train"].assign(denied=0)
    with pytest.raises(window.WindowError, match="one class"):
        window.materialize({**splits, "train": one_class}, tmp_path / "d", PERIOD)
    with pytest.raises(window.WindowError, match="missing"):
        window.check_window(tmp_path / "nothing", PERIOD)


def test_missing_feed_module_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "nsh_pipeline.stream", None)
    with pytest.raises(window.WindowError, match="build_latest_window"):
        window.build_window(PERIOD, tmp_path / "w")


def test_count_labels(tmp_path):
    assert window.count_labels(PERIOD, tmp_path) is None
    (tmp_path / PERIOD).mkdir()
    pd.DataFrame({"swipe_id": ["a", "b", "c"], "denied": [1, None, 0]}).to_parquet(tmp_path / PERIOD / "labels.parquet")
    assert window.count_labels(PERIOD, tmp_path) == 2


def test_window_summary_describes_what_was_trained_on(tmp_path):
    out = window.build_window(PERIOD, tmp_path / "w", builder=sample_window)
    summary = window.window_summary(out, PERIOD)
    assert set(summary["splits"]) == set(SPLITS) and summary["through_period"] == PERIOD
    assert summary["from"] <= summary["to"] <= "2025-07-31"
    assert window.window_label(summary) == f"{summary['from']}..{summary['to']} (through {PERIOD})"
