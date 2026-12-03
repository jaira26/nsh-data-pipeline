"""Feed stage: data/processed -> data/stream/<YYYY-MM>/, one folder per month of new data.

    python -m nsh_pipeline.stream.feed --processed-dir data/processed --params params.yaml            # every month
    python -m nsh_pipeline.stream.feed --processed-dir data/processed --params params.yaml --period 2025-05

A month folder is what arrives at the end of that month (as_of = the month's last day):

    swipes.parquet           the month's swipes, outcome columns (status, paid_usd, denied_usd) empty
    labels.parquet           swipe_id, service_date, status, paid_usd, denied_usd, denied, label_available_date
                             (= service_date + label_delay_days; a label may arrive after the month ends)
    claims / tickets / bill_lines / reserves / ledger / commissions.parquet
                             rows whose event date is in the month (claims, tickets: closes after as_of undone)
    clients / members / member_benefits.parquet
                             snapshot at as_of: nobody hired or enrolled later; later terminations not yet known
    manifest.json            period, as_of, label_delay_days, rows and SHA-256 per file

No randomness: the same processed data gives byte-identical months. ``load_feed(stream_dir, through)`` puts the
months back together exactly as they were known at the end of ``through``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import pandas as pd

from nsh_pipeline.config import load_params

logger = logging.getLogger(__name__)

DEFAULT_OUT_DIR = Path("data/stream")
DEFAULT_LABEL_DELAY_DAYS = 30

# event tables: rows belong to the month of this date
EVENT_DATE = {
    "swipes": "service_date",
    "claims": "created_at",
    "tickets": "created_at",
    "bill_lines": "billing_month",
    "reserves": "month",
    "ledger": "effective_date",
    "commissions": "commission_month",
}
# closes after as_of had not happened yet when the month was delivered
CLOSE_DATE = {"claims": "closed_at", "tickets": "closed_at"}
# snapshot tables: (start column: dropped if after as_of, end column: unknown if after as_of)
SNAPSHOT = {
    "clients": ("client_since", None),
    "members": ("hire_date", "term_date"),
    "member_benefits": ("effective_date", "term_date"),
}
OUTCOME_COLUMNS = ("status", "paid_usd", "denied_usd")
LABEL_COLUMNS = ["swipe_id", "service_date", "status", "paid_usd", "denied_usd", "denied", "label_available_date"]
DECIDED = {"Approved": 0, "Partial": 0, "Denied": 1}  # same rule as modeling.features (Pended = no label)
OPTIONAL_TABLES = {"commissions"}  # generator 2.0+ only
MANIFEST = "manifest.json"


def settings(params: dict) -> dict:
    feed = params.get("data_feed") or {}
    return {"out_dir": feed.get("out_dir", str(DEFAULT_OUT_DIR)),
            "label_delay_days": int(feed.get("label_delay_days", DEFAULT_LABEL_DELAY_DAYS))}


def month_bounds(period: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """'2025-05' -> (2025-05-01 00:00 UTC, 2025-05-31 23:59:59.999999 UTC)."""
    p = pd.Period(period, freq="M")
    return p.start_time.tz_localize("UTC"), p.end_time.tz_localize("UTC")


def as_of_date(period: str) -> pd.Timestamp:
    """The delivery date of a month: its last day (UTC midnight)."""
    return month_bounds(period)[1].normalize()


def periods(processed_dir) -> list[str]:
    """Every month that has swipes, oldest first."""
    dates = pd.read_parquet(Path(processed_dir) / "swipes.parquet", columns=["service_date"])["service_date"]
    months = pd.to_datetime(dates, utc=True).dt.tz_localize(None).dt.to_period("M").dropna().unique()
    return [str(p) for p in sorted(months)]


def load_tables(processed_dir) -> dict[str, pd.DataFrame]:
    processed_dir = Path(processed_dir)
    tables = {}
    for name in list(EVENT_DATE) + list(SNAPSHOT):
        path = processed_dir / f"{name}.parquet"
        if not path.exists() and name in OPTIONAL_TABLES:
            continue
        tables[name] = pd.read_parquet(path)
    return tables


def labels_for(swipes: pd.DataFrame, label_delay_days: int) -> pd.DataFrame:
    labels = swipes[["swipe_id", "service_date", *OUTCOME_COLUMNS]].copy()
    labels["denied"] = labels["status"].map(DECIDED).astype("Int64")
    labels["label_available_date"] = labels["service_date"] + pd.Timedelta(days=label_delay_days)
    return labels[LABEL_COLUMNS].reset_index(drop=True)


def month_tables(tables: dict[str, pd.DataFrame], period: str, label_delay_days: int) -> dict[str, pd.DataFrame]:
    """The tables delivered at the end of ``period`` (see the module docstring)."""
    start, end = month_bounds(period)
    as_of = as_of_date(period)
    out = {}
    for name, col in EVENT_DATE.items():
        if name not in tables:
            continue
        df = tables[name]
        df = df[(df[col] >= start) & (df[col] <= end)].copy()
        if name in CLOSE_DATE:
            close = CLOSE_DATE[name]
            df[close] = df[close].where(df[close].isna() | (df[close] <= end), pd.NaT)
        out[name] = df
    swipes = out["swipes"]
    out["labels"] = labels_for(swipes, label_delay_days)
    for column in OUTCOME_COLUMNS:  # outcomes travel only in labels.parquet (empty, same dtype)
        swipes[column] = swipes[column].where(pd.Series(False, index=swipes.index))
    for name, (start_col, end_col) in SNAPSHOT.items():
        df = tables[name]
        df = df[df[start_col].isna() | (df[start_col] <= as_of)].copy()
        if end_col:
            df[end_col] = df[end_col].where(df[end_col].isna() | (df[end_col] <= as_of), pd.NaT)
        out[name] = df
    return {name: df.sort_values(df.columns[0], kind="stable").reset_index(drop=True) for name, df in out.items()}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_month(tables: dict[str, pd.DataFrame], period: str, out_dir, label_delay_days: int) -> dict:
    """Write one month folder; return its manifest."""
    folder = Path(out_dir) / period
    folder.mkdir(parents=True, exist_ok=True)
    month = month_tables(tables, period, label_delay_days)
    as_of = as_of_date(period)
    files = {}
    for name, df in month.items():
        path = folder / f"{name}.parquet"
        df.to_parquet(path, index=False)
        files[path.name] = {"rows": len(df), "sha256": _sha256(path)}
    labels = month["labels"]
    manifest = {
        "period": period,
        "as_of": as_of.date().isoformat(),
        "label_delay_days": label_delay_days,
        "labels_available_at_as_of": int((labels["label_available_date"] <= as_of).sum()),
        "labels_complete_on": (labels["label_available_date"].max().date().isoformat() if len(labels) else None),
        "files": files,
    }
    (folder / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


def build_feed(processed_dir, out_dir=DEFAULT_OUT_DIR, *, label_delay_days=DEFAULT_LABEL_DELAY_DAYS,
               only: list[str] | None = None) -> list[dict]:
    """Write every month (or only the given periods) of the processed data as feed folders."""
    tables = load_tables(processed_dir)
    wanted = only or periods(processed_dir)
    manifests = []
    for period in wanted:
        manifest = write_month(tables, period, out_dir, label_delay_days)
        logger.info("Wrote %s: %d swipes, %d labels known at %s", period, manifest["files"]["swipes.parquet"]["rows"],
                    manifest["labels_available_at_as_of"], manifest["as_of"])
        manifests.append(manifest)
    return manifests


def available_periods(stream_dir) -> list[str]:
    return sorted(p.name for p in Path(stream_dir).iterdir() if (p / MANIFEST).exists())


def load_labels(stream_dir, as_of) -> pd.DataFrame:
    """Every label (from any month) that has arrived by ``as_of``."""
    as_of = pd.Timestamp(as_of)
    as_of = as_of.tz_localize("UTC") if as_of.tzinfo is None else as_of
    frames = [pd.read_parquet(Path(stream_dir) / p / "labels.parquet") for p in available_periods(stream_dir)]
    labels = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=LABEL_COLUMNS)
    return labels[labels["label_available_date"] <= as_of].reset_index(drop=True)


def load_feed(stream_dir, through: str) -> dict[str, pd.DataFrame]:
    """The processed tables as known at the end of ``through``: months up to it, labels arrived by then.

    Swipes whose label has not arrived keep empty outcome columns (the training set treats them as undecided).
    """
    stream_dir = Path(stream_dir)
    months = [p for p in available_periods(stream_dir) if p <= through]
    if through not in months:
        raise FileNotFoundError(f"{stream_dir / through} not found: run the feed stage for {through} first")
    tables: dict[str, pd.DataFrame] = {}
    for name in EVENT_DATE:
        frames = [pd.read_parquet(stream_dir / p / f"{name}.parquet") for p in months
                  if (stream_dir / p / f"{name}.parquet").exists()]
        if frames:
            tables[name] = pd.concat(frames, ignore_index=True)
    for name in SNAPSHOT:
        tables[name] = pd.read_parquet(stream_dir / through / f"{name}.parquet")
    labels = load_labels(stream_dir, as_of_date(through)).set_index("swipe_id")
    swipes = tables["swipes"]
    for column in OUTCOME_COLUMNS:
        swipes[column] = swipes["swipe_id"].map(labels[column])
    return tables


def main(argv=None) -> list[dict]:
    parser = argparse.ArgumentParser(description="Write the processed data as monthly feed folders.")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--out-dir", default=None, help="default: params.yaml data_feed.out_dir")
    parser.add_argument("--period", action="append", help="YYYY-MM (repeatable); default: every month")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    feed = settings(load_params(args.params))
    manifests = build_feed(args.processed_dir, args.out_dir or feed["out_dir"],
                           label_delay_days=feed["label_delay_days"], only=args.period)
    print(json.dumps([{k: m[k] for k in ("period", "as_of", "labels_available_at_as_of")} for m in manifests],
                     indent=2))
    return manifests


if __name__ == "__main__":  # pragma: no cover
    main()
