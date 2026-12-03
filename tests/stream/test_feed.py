"""Monthly feed: each month holds only its own data, labels arrive late, same input -> identical months."""
import json

import pandas as pd
import pytest

from nsh_pipeline.stream.feed import (
    LABEL_COLUMNS, OUTCOME_COLUMNS, as_of_date, available_periods, build_feed, load_feed, load_labels, main,
    month_bounds, periods,
)
from tests.stream.conftest import DELAY


def read(stream_dir, period, name):
    return pd.read_parquet(stream_dir / period / f"{name}.parquet")


def test_one_folder_per_month_of_swipes(processed_dir, stream_dir):
    months = periods(processed_dir)
    assert available_periods(stream_dir) == months
    assert len(months) >= 12 and months[-1] == "2025-06"


def test_month_bounds_and_as_of():
    start, end = month_bounds("2024-02")
    assert start == pd.Timestamp("2024-02-01", tz="UTC") and end.date().isoformat() == "2024-02-29"
    assert as_of_date("2024-02") == pd.Timestamp("2024-02-29", tz="UTC")


def test_every_swipe_is_delivered_exactly_once(processed_dir, stream_dir):
    delivered = pd.concat([read(stream_dir, p, "swipes") for p in available_periods(stream_dir)])
    processed = pd.read_parquet(processed_dir / "swipes.parquet")
    assert delivered["swipe_id"].is_unique
    assert set(delivered["swipe_id"]) == set(processed["swipe_id"])


def test_event_rows_stay_in_their_month(stream_dir):
    for period in available_periods(stream_dir):
        start, end = month_bounds(period)
        for name, col in (("swipes", "service_date"), ("claims", "created_at"), ("tickets", "created_at"),
                          ("ledger", "effective_date"), ("bill_lines", "billing_month")):
            dates = read(stream_dir, period, name)[col]
            assert ((dates >= start) & (dates <= end)).all(), (period, name)


def test_swipe_outcomes_only_travel_in_labels(stream_dir):
    for period in available_periods(stream_dir):
        swipes = read(stream_dir, period, "swipes")
        labels = read(stream_dir, period, "labels")
        for column in OUTCOME_COLUMNS:
            assert swipes[column].isna().all(), (period, column)
        assert list(labels.columns) == LABEL_COLUMNS
        assert sorted(labels["swipe_id"]) == sorted(swipes["swipe_id"])


def test_labels_arrive_label_delay_days_after_the_swipe(stream_dir):
    labels = read(stream_dir, "2025-03", "labels")
    gap = (labels["label_available_date"] - labels["service_date"]).dt.days
    assert gap.eq(DELAY).all()
    decided = labels["status"].isin(["Approved", "Partial", "Denied"])
    assert labels.loc[decided, "denied"].notna().all() and labels.loc[~decided, "denied"].isna().all()


def test_manifest_counts_labels_known_at_month_end(stream_dir):
    manifest = json.loads((stream_dir / "2025-03" / "manifest.json").read_text(encoding="utf-8"))
    labels = read(stream_dir, "2025-03", "labels")
    assert manifest["as_of"] == "2025-03-31" and manifest["label_delay_days"] == DELAY
    assert manifest["labels_available_at_as_of"] == int((labels["label_available_date"] <= as_of_date("2025-03")).sum())
    assert manifest["files"]["swipes.parquet"]["rows"] == len(labels)


def test_snapshots_hold_nothing_from_after_the_month(stream_dir):
    as_of = as_of_date("2024-09")
    members = read(stream_dir, "2024-09", "members")
    assert (members["hire_date"].dropna() <= as_of).all()
    assert (members["term_date"].dropna() <= as_of).all()
    benefits = read(stream_dir, "2024-09", "member_benefits")
    assert (benefits["effective_date"].dropna() <= as_of).all()


def test_closes_after_the_month_are_not_yet_known(stream_dir):
    for period in available_periods(stream_dir):
        end = month_bounds(period)[1]
        for name in ("claims", "tickets"):
            closed = read(stream_dir, period, name)["closed_at"].dropna()
            assert (closed <= end).all(), (period, name)


def test_same_input_gives_identical_months(processed_dir, stream_dir, tmp_path):
    again = build_feed(processed_dir, tmp_path, label_delay_days=DELAY)
    for manifest in again:
        original = json.loads((stream_dir / manifest["period"] / "manifest.json").read_text(encoding="utf-8"))
        assert manifest == original


def test_load_labels_only_returns_arrived_labels(stream_dir):
    as_of = as_of_date("2025-02")
    labels = load_labels(stream_dir, as_of)
    assert len(labels) and (labels["label_available_date"] <= as_of).all()
    assert len(load_labels(stream_dir, "2000-01-01")) == 0


def test_load_feed_rebuilds_what_was_known_at_month_end(stream_dir):
    tables = load_feed(stream_dir, "2025-02")
    swipes = tables["swipes"]
    as_of = as_of_date("2025-02")
    assert swipes["service_date"].max() <= as_of
    late = swipes["service_date"] > as_of - pd.Timedelta(days=DELAY)
    assert swipes.loc[late, "status"].isna().all()          # labels not arrived yet
    assert swipes.loc[~late, "status"].notna().all()        # older swipes have their outcome


def test_load_feed_needs_the_month(stream_dir):
    with pytest.raises(FileNotFoundError, match="2031-01"):
        load_feed(stream_dir, "2031-01")


def test_cli_writes_one_period(processed_dir, tmp_path, capsys):
    params = tmp_path / "params.yaml"
    params.write_text("data_feed:\n  label_delay_days: 10\n", encoding="utf-8")
    manifests = main(["--processed-dir", str(processed_dir), "--params", str(params),
                      "--out-dir", str(tmp_path / "out"), "--period", "2025-04"])
    assert [m["period"] for m in manifests] == ["2025-04"] and manifests[0]["label_delay_days"] == 10
    assert '"2025-04"' in capsys.readouterr().out
