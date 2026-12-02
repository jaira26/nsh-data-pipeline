"""The data a retrain uses: the newest feed period and the latest data window (task assigner §2.1, §2.6).

The window itself is built by the production data feed (Jairaghavendra):
    nsh_pipeline.stream.feed.build_latest_window(through_period) -> training set in the phase-2 splits format
This module calls it, writes the result to a folder the model pipeline can read (data_dir), and checks
that it follows the training-data contract and holds no swipe after the period it was built through.
"""
from __future__ import annotations

import calendar
import inspect
import json
import re
from pathlib import Path

import pandas as pd

from nsh_pipeline.modeling.dataset import (
    DATASET_CARD, LABEL_COLUMN, SPLITS, TRAINING_COLUMNS, load_split, split_path,
)

PERIOD = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


class WindowError(RuntimeError):
    """The latest data window could not be built or breaks the training-data contract."""


def check_period(period: str) -> str:
    if not PERIOD.match(str(period)):
        raise ValueError(f"Period must look like YYYY-MM, got {period!r}")
    return str(period)


def period_end(period: str) -> pd.Timestamp:
    """Last day of a YYYY-MM period."""
    year, month = map(int, check_period(period).split("-"))
    return pd.Timestamp(year, month, calendar.monthrange(year, month)[1])


def feed_periods(stream_dir) -> list[str]:
    """Feed periods on disk (data/stream/<YYYY-MM>/), oldest first."""
    root = Path(stream_dir)
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and PERIOD.match(p.name))


def resolve_period(period: str, stream_dir) -> str:
    """'latest' -> the newest feed period; anything else is checked and returned."""
    if period != "latest":
        return check_period(period)
    periods = feed_periods(stream_dir)
    if not periods:
        raise WindowError(f"No feed periods in {stream_dir}: build the production data feed first")
    return periods[-1]


def count_labels(period: str, stream_dir) -> int | None:
    """Labelled swipes in data/stream/<period>/labels.parquet (None when the file is not there)."""
    path = Path(stream_dir) / period / "labels.parquet"
    if not path.exists():
        return None
    return int(pd.read_parquet(path, columns=[LABEL_COLUMN])[LABEL_COLUMN].notna().sum())


def service_dates(frame: pd.DataFrame) -> pd.Series:
    """service_date as naive dates (the split files store them timezone-aware)."""
    dates = pd.to_datetime(frame["service_date"])
    return dates.dt.tz_localize(None) if dates.dt.tz is not None else dates


def _feed_builder():
    try:
        from nsh_pipeline.stream import feed
    except ImportError as exc:
        raise WindowError("nsh_pipeline.stream.feed is not installed: the production data feed "
                          "(task assigner §2.1) provides build_latest_window") from exc
    return feed.build_latest_window


def build_window(through_period: str, out_dir, *, params: dict | None = None, stream_dir="data/stream",
                 builder=None) -> Path:
    """Build the latest data window through `through_period` into out_dir; return out_dir.

    `builder` defaults to nsh_pipeline.stream.feed.build_latest_window. Only the keyword arguments
    its signature accepts are passed (out_dir, params, stream_dir). It may write the splits itself
    and return the folder, or return {"train": df, "validation": df, "test": df[, "card": {...}]}.
    """
    builder = builder or _feed_builder()
    out_dir = Path(out_dir)
    offered = {"out_dir": out_dir, "params": params, "stream_dir": Path(stream_dir)}
    accepted = inspect.signature(builder).parameters
    result = builder(check_period(through_period), **{k: v for k, v in offered.items() if k in accepted})
    return materialize(result, out_dir, through_period)


def materialize(result, out_dir, through_period: str) -> Path:
    """Put the builder's result in out_dir (split files + dataset card) and validate it."""
    out_dir = Path(out_dir)
    if isinstance(result, dict):
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in SPLITS:
            if name not in result:
                raise WindowError(f"The window has no {name!r} split")
            result[name].to_parquet(split_path(name, out_dir), index=False)
        card = result.get("card")
        if card is not None:
            (out_dir / DATASET_CARD).write_text(json.dumps(card, indent=2, default=str), encoding="utf-8")
    elif isinstance(result, (str, Path)) and Path(result).resolve() != out_dir.resolve():
        source = Path(result)
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in [*(f"{s}.parquet" for s in SPLITS), DATASET_CARD]:
            if (source / name).exists():
                (out_dir / name).write_bytes((source / name).read_bytes())
    if not (out_dir / DATASET_CARD).exists():
        card = {"data_version": f"stream-through-{through_period}", "source_data": {"window_through": through_period}}
        (out_dir / DATASET_CARD).write_text(json.dumps(card, indent=2), encoding="utf-8")
    check_window(out_dir, through_period)
    return out_dir


def check_window(data_dir, through_period: str) -> None:
    """Contract checks: every split exists with TRAINING_COLUMNS, has both classes in train, and no swipe
    is dated after the period the window was built through (that would be data from the future)."""
    end = period_end(through_period)
    for name in SPLITS:
        if not split_path(name, data_dir).exists():
            raise WindowError(f"{split_path(name, data_dir)} is missing")
        frame = load_split(name, data_dir)
        missing = [c for c in TRAINING_COLUMNS if c not in frame.columns]
        if missing:
            raise WindowError(f"{name} split is missing training columns {missing}")
        if frame.empty:
            raise WindowError(f"{name} split is empty")
        latest = service_dates(frame).max()
        if latest.normalize() > end:
            raise WindowError(f"{name} split has swipes up to {latest:%Y-%m-%d}, after {through_period}")
    if load_split("train", data_dir)[LABEL_COLUMN].nunique() < 2:
        raise WindowError("train split has only one class: the model cannot be trained")


def window_summary(data_dir, through_period: str) -> dict:
    """What the retrain trained on: date range and rows per split (logged to MLflow and the report)."""
    splits = {}
    for name in SPLITS:
        frame = load_split(name, data_dir)
        dates = service_dates(frame)
        splits[name] = {"rows": int(len(frame)), "from": f"{dates.min():%Y-%m-%d}", "to": f"{dates.max():%Y-%m-%d}",
                        "denial_rate": round(float(frame[LABEL_COLUMN].mean()), 4)}
    card_path = Path(data_dir) / DATASET_CARD
    card = json.loads(card_path.read_text(encoding="utf-8")) if card_path.exists() else {}
    return {"through_period": through_period, "data_dir": str(data_dir), "data_version": card.get("data_version"),
            "from": splits["train"]["from"], "to": max(s["to"] for s in splits.values()), "splits": splits}


def window_label(summary: dict) -> str:
    """Short text for tags and alerts, e.g. '2025-01-01..2025-09-30 (through 2025-09)'."""
    return f"{summary['from']}..{summary['to']} (through {summary['through_period']})"
