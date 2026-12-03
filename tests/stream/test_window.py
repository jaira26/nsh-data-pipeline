"""build_latest_window: phase-2 splits, only labels that had arrived, nothing after the window."""
import json

import pandas as pd
import pytest

from nsh_pipeline.modeling.dataset import DATASET_CARD, LABEL_COLUMN, SPLITS, TRAINING_COLUMNS, load_split
from nsh_pipeline.modeling.features import build_training_frame, load_processed
from nsh_pipeline.stream.window import build_latest_window, main, window_dates


@pytest.fixture(scope="module")
def window(stream_dir, tmp_path_factory):
    out = tmp_path_factory.mktemp("training")
    params = {"data_feed": {"label_delay_days": 30, "latest_window": {"validation_days": 30, "test_days": 30}}}
    card = build_latest_window("2025-05", stream_dir, out, params=params)
    return card, out


def test_window_dates():
    dates = window_dates("2025-05", 30, 30, 30)
    assert dates["as_of"].date().isoformat() == "2025-05-31"
    assert dates["labelled_through"].date().isoformat() == "2025-05-01"
    assert dates["test_start"].date().isoformat() == "2025-04-02"
    assert dates["validation_start"].date().isoformat() == "2025-03-03"
    assert dates["train_start"] is None
    assert window_dates("2025-05", 30, 30, 30, train_months=6)["train_start"].date().isoformat() == "2024-09-03"


def test_writes_the_phase2_split_files(window):
    card, out = window
    for name in SPLITS:
        assert list(load_split(name, out).columns) == TRAINING_COLUMNS
    assert json.loads((out / DATASET_CARD).read_text(encoding="utf-8")) == card
    assert card["window"]["through_period"] == "2025-05" and card["window"]["label_delay_days"] == 30


def test_splits_are_ordered_and_disjoint(window):
    _, out = window
    train, validation, test = (load_split(name, out) for name in SPLITS)
    assert train["service_date"].max() < validation["service_date"].min()
    assert validation["service_date"].max() < test["service_date"].min()
    ids = [set(df["swipe_id"]) for df in (train, validation, test)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])


def test_no_row_after_the_last_labelled_day(window):
    card, out = window
    last = pd.Timestamp(card["window"]["labelled_through"], tz="UTC") + pd.Timedelta(days=1)
    for name in SPLITS:
        assert (load_split(name, out)["service_date"] < last).all()


def test_rows_match_the_phase2_frame_for_the_same_period(window, processed_dir):
    """Same swipes, labels and history features as the phase-2 builder on the full data, cut at the window."""
    card, out = window
    window_rows = pd.concat([load_split(name, out) for name in SPLITS]).set_index("swipe_id").sort_index()
    full = build_training_frame(load_processed(processed_dir)).set_index("swipe_id")
    full = full.loc[window_rows.index]
    for column in (LABEL_COLUMN, "amount_usd", "prior_denials_90d", "tenure_days", "service_category"):
        assert window_rows[column].tolist() == full[column].tolist(), column


def test_train_months_limits_history(stream_dir, tmp_path):
    params = {"data_feed": {"label_delay_days": 30, "latest_window": {"train_months": 2}}}
    card = build_latest_window("2025-05", stream_dir, tmp_path, params=params)
    assert card["splits"]["train"]["start"] >= "2025-01-03"


def test_cli(stream_dir, tmp_path, capsys):
    params = tmp_path / "params.yaml"
    params.write_text("data_feed:\n  label_delay_days: 30\n", encoding="utf-8")
    card = main(["--through", "2025-06", "--params", str(params), "--stream-dir", str(stream_dir),
                 "--out-dir", str(tmp_path / "training")])
    assert card["window"]["labelled_through"] == "2025-05-31"
    assert '"through_period": "2025-06"' in capsys.readouterr().out
