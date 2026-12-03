"""Latest-window training set: the denial training data as known at the end of a month (phase-2 format).

    python -m nsh_pipeline.stream.window --through 2025-05 --params params.yaml [--out-dir data/training]

What the retraining step calls. Built only from data/stream months up to ``through``, with only the labels
that had arrived by its last day, so a retrain never sees an outcome before it was available:

    labelled_through = as_of - label_delay_days     (last service date whose label has surely arrived)
    test       = the last test_days up to labelled_through
    validation = the validation_days before that
    train      = everything earlier (or the last train_months, when set)

Features, label and file layout are the phase-2 ones (modeling.features / modeling.split): train / validation /
test Parquet files plus dataset_card.json, so the existing train -> gate -> bias -> registry pipeline runs on it
unchanged. The card adds the window facts (through_period, as_of, labelled_through, label_delay_days).
"""
from __future__ import annotations

import argparse
import json
import logging

import pandas as pd

from nsh_pipeline.config import load_params
from nsh_pipeline.modeling.features import build_training_frame
from nsh_pipeline.modeling.split import dataset_card, split_by_time, write_training_set
from nsh_pipeline.stream.feed import DEFAULT_OUT_DIR, as_of_date, load_feed, settings

logger = logging.getLogger(__name__)

DEFAULT_WINDOW = {"validation_days": 30, "test_days": 30, "train_months": None}


def window_settings(params: dict) -> dict:
    window = ((params.get("data_feed") or {}).get("latest_window")) or {}
    return {**DEFAULT_WINDOW, **{k: v for k, v in window.items() if v is not None or k == "train_months"}}


def window_dates(through_period: str, label_delay_days: int, validation_days: int, test_days: int,
                 train_months: int | None = None) -> dict[str, pd.Timestamp | None]:
    as_of = as_of_date(through_period)
    labelled_through = as_of - pd.Timedelta(days=label_delay_days)
    test_start = labelled_through - pd.Timedelta(days=test_days - 1)
    validation_start = test_start - pd.Timedelta(days=validation_days)
    train_start = validation_start - pd.DateOffset(months=train_months) if train_months else None
    return {"as_of": as_of, "labelled_through": labelled_through, "test_start": test_start,
            "validation_start": validation_start, "train_start": train_start}


def build_latest_window(through_period: str, stream_dir=DEFAULT_OUT_DIR, out_dir="data/training", *,
                        params: dict | None = None) -> dict:
    """Write the training splits as known at the end of ``through_period``; return the dataset card."""
    params = params or {}
    feed = settings(params)
    window = window_settings(params)
    dates = window_dates(through_period, feed["label_delay_days"], window["validation_days"], window["test_days"],
                         window["train_months"])
    frame = build_training_frame(load_feed(stream_dir, through_period))
    keep = frame["service_date"] <= dates["labelled_through"] + pd.Timedelta(hours=23, minutes=59, seconds=59)
    if dates["train_start"] is not None:
        keep &= frame["service_date"] >= dates["train_start"]
    frame = frame[keep].reset_index(drop=True)
    splits = split_by_time(frame, dates["validation_start"], dates["test_start"])
    split_settings = {"validation_start": dates["validation_start"].date().isoformat(),
                      "test_start": dates["test_start"].date().isoformat()}
    card = dataset_card(splits, split_settings, {"stream_dir": str(stream_dir)})
    card["window"] = {
        "through_period": through_period,
        "as_of": dates["as_of"].date().isoformat(),
        "labelled_through": dates["labelled_through"].date().isoformat(),
        "label_delay_days": feed["label_delay_days"],
        "validation_days": window["validation_days"],
        "test_days": window["test_days"],
        "train_months": window["train_months"],
    }
    write_training_set(splits, out_dir, card)
    for name, info in card["splits"].items():
        logger.info("Wrote %s: %d rows, %.1f%% denied (%s to %s)", name, info["rows"], 100 * info["positive_rate"],
                    info["start"], info["end"])
    return card


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description="Build the denial training set as known at a month end.")
    parser.add_argument("--through", required=True, help="last month of data, YYYY-MM")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--stream-dir", default=None, help="default: params.yaml data_feed.out_dir")
    parser.add_argument("--out-dir", default=None, help="default: params.yaml training_data.out_dir")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    params = load_params(args.params)
    card = build_latest_window(args.through, args.stream_dir or settings(params)["out_dir"],
                               args.out_dir or params.get("training_data", {}).get("out_dir", "data/training"),
                               params=params)
    print(json.dumps({"window": card["window"], "splits": card["splits"]}, indent=2))
    return card


if __name__ == "__main__":  # pragma: no cover
    main()
