"""The Evidently data-drift report (HTML), and the only place Evidently is imported.

    info = drift_report(reference, current, numeric=[...], categorical=[...], path=".../evidently_data_drift.html")
    info["evidently_report"]    the HTML path, or "unavailable"
    info["evidently_reason"]    why it is unavailable (only then)
    info["evidently_share_drifted"], info["evidently_drifted_columns"]   Evidently's own view, for reference only

The report is for people. Retrain decisions come from monitoring/stats.py (scipy), so a broken Evidently never
changes a decision: any failure (import or run) is logged as a warning and recorded as "unavailable" + reason.

Telemetry is off: DO_NOT_TRACK and EVIDENTLY_DISABLE_TELEMETRY are set before Evidently is imported.

pandas 3 shim (decision 109): Evidently 0.7.23 imports pandas.core.dtypes.common.infer_dtype_from_object, which
pandas 3 removed. The shim is installed only when that attribute is actually missing (a feature check, not a
version check), so it disappears by itself on a pandas or Evidently that does not need it.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)
UNAVAILABLE = "unavailable"


def _telemetry_off() -> None:
    os.environ["DO_NOT_TRACK"] = "1"
    os.environ["EVIDENTLY_DISABLE_TELEMETRY"] = "1"


def install_pandas_shim() -> bool:
    """Add infer_dtype_from_object back to pandas when it is missing (decision 109). Returns True if installed."""
    import pandas.core.dtypes.common as common
    if hasattr(common, "infer_dtype_from_object"):
        return False
    common.infer_dtype_from_object = lambda dtype: pd.api.types.pandas_dtype(dtype).type
    return True


def _import_evidently():
    _telemetry_off()
    install_pandas_shim()
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset
    return DataDefinition, Dataset, Report, DataDriftPreset


def _summary(snapshot_dict: dict) -> tuple[float | None, list[str]]:
    share, drifted = None, []
    for metric in snapshot_dict.get("metrics", []):
        name, value = str(metric.get("metric_name", "")), metric.get("value")
        if name.startswith("DriftedColumnsCount") and isinstance(value, dict):
            share = value.get("share")
        elif name.startswith("ValueDrift(") and isinstance(value, (int, float)):
            column = name.split("column=", 1)[1].split(",", 1)[0]
            threshold = float(name.rsplit("threshold=", 1)[1].rstrip(")")) if "threshold=" in name else 0.05
            if value < threshold:                       # p-value methods: drift when below the threshold
                drifted.append(column)
    return share, sorted(drifted)


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, *, numeric: list[str], categorical: list[str],
                 path) -> dict:
    """Write the HTML report to ``path``; never raises (see the module docstring)."""
    try:
        DataDefinition, Dataset, Report, DataDriftPreset = _import_evidently()
        columns = list(numeric) + list(categorical)
        definition = DataDefinition(numerical_columns=list(numeric), categorical_columns=list(categorical))
        ref = Dataset.from_pandas(_prepare(reference[columns], categorical), data_definition=definition)
        cur = Dataset.from_pandas(_prepare(current[columns], categorical), data_definition=definition)
        snapshot = Report([DataDriftPreset()]).run(current_data=cur, reference_data=ref)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(path))
        share, drifted = _summary(snapshot.dict())
        return {"evidently_report": str(path).replace("\\", "/"), "evidently_share_drifted": share,
                "evidently_drifted_columns": drifted}
    except Exception as err:  # noqa: BLE001 - the report is optional; the decision never depends on it
        reason = f"{type(err).__name__}: {str(err).splitlines()[0][:300] if str(err) else 'no message'}"
        logger.warning("Evidently report unavailable (%s); the decision uses the scipy statistics", reason)
        return {"evidently_report": UNAVAILABLE, "evidently_reason": reason}


def _prepare(frame: pd.DataFrame, categorical: list[str]) -> pd.DataFrame:
    out = frame.copy()
    for column in categorical:
        out[column] = out[column].astype("object").where(out[column].notna(), None).astype(str)
    return out.reset_index(drop=True)
