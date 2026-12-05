"""Denial-model monitoring for one month -> reports/monitoring/denial/<period>/decision.json.

    python -m nsh_pipeline.monitoring.denial --period 2025-05
    python -m nsh_pipeline.monitoring.denial --period 2025-05 --scenario late_labels \
        --out-dir reports/monitoring/scenarios/late_labels/denial

Read by Kalpan's retraining.run; keeps every key the PR #36 trigger read (period, model_version, retrain, reasons,
performance.labels_available as an int).

Inputs: the monthly feed (data_feed.out_dir, data/stream/<YYYY-MM>/), the phase-2 training split the production
model was trained on (training_data.out_dir: train / validation / test parquet), and the production model
(model.models_dir/best, version from the registry's production record).

Data drift (decision 132): the month's swipes, featurised as known at the month's last day (as_of), against the
TRAIN split. Numeric features: PSI on train-quantile bins (> psi_threshold) or KS (p < ks_p_value with a statistic
above ks_min_statistic). Categorical features: chi-square p < chi2_p_value and Jensen-Shannon distance >
js_threshold. Calendar features (service_month) are reported but not counted: inside one month they are constant,
so they always differ from the training spread. Retrain when any counted numeric feature has PSI >= psi_severe or
share_drifted >= share_threshold; PSI in [psi_warn, psi_severe) is a "Warning: " reason that does not retrain
(decision 135).

Performance (decision 133): labels arrive label_delay_days after the swipe, so a month's own swipes are not labelled
by its last day. Performance is measured on the swipes of the last performance_months months (this one included)
whose label_available_date <= as_of. Fewer than min_labels such labels -> a drift-only decision (metrics null).
Otherwise PR-AUC, recall, precision and F1 at the production threshold; retrain when PR-AUC falls more than
max_pr_auc_drop below the production model's PR-AUC on its own test split (the main trigger), or below the safety
minimum min_pr_auc (decision 136).

Scenarios (params.yaml -> stream.scenarios): data_shift (features), late_labels (share of labels delayed by
extra_delay_days), concept_drift (flip_category's denials become rare and the largest other category's common).
Exit code 0 when decision.json is written, 2 when the run cannot start or the month's data lacks a model feature
(a "schema_error" decision.json with retrain false and the reason is still written; decision 139).
"""
from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from nsh_pipeline.config import load_params
from nsh_pipeline.modeling.dataset import CATEGORICAL_FEATURES, FEATURE_COLUMNS, LABEL_COLUMN, NUMERIC_FEATURES
from nsh_pipeline.monitoring import stats
from nsh_pipeline.monitoring.evidently_report import drift_report
from nsh_pipeline.monitoring.run import monitoring_settings, scenario_names
from nsh_pipeline.monitoring.scenarios import period_seed, scenario_settings, shift_frame
from nsh_pipeline.monitoring.schema import check_period, empty_denial_decision
from nsh_pipeline.validation.common import write_json

logger = logging.getLogger(__name__)


class DenialSetupError(RuntimeError):
    """The denial monitoring run cannot start (exit code 2)."""


class DenialSchemaError(DenialSetupError):
    """The month's data lacks a model feature (decision 139): a ``schema_error`` decision is written, exit code 2.

    ``missing``: feature or source columns absent from the month's data; ``empty``: features present but null on
    every swipe of the month (a column dropped from this month's feed only)."""

    def __init__(self, period: str, missing=(), empty=(), unfeaturised: int = 0):
        self.period, self.missing, self.empty = period, sorted(missing), sorted(empty)
        parts = []
        if self.missing:
            parts.append(f"column(s) missing: {', '.join(self.missing)}")
        if self.empty:
            parts.append(f"feature(s) empty on every swipe of the month: {', '.join(self.empty)}")
        if unfeaturised:
            parts.append(f"none of the month's {unfeaturised} swipes could be featurised (a required source column "
                         "is empty)")
        self.reason = (f"Schema error in the {period} feed: {'; '.join(parts)}. The denial model cannot be scored on "
                       "this month, so no drift or performance decision was taken and retrain is false. Fix the "
                       "feed or the feature contract (modeling.dataset.FEATURE_COLUMNS) and re-run.")
        super().__init__(self.reason)
        self.decision: dict | None = None


def _missing_columns(err: KeyError) -> list[str]:
    """Column names in a pandas KeyError ("['a', 'b'] not in index" or 'a')."""
    names = re.findall(r"'([^']+)'", str(err))
    return names or [str(err.args[0]) if err.args else "unknown"]


def denial_settings(params: dict) -> dict:
    settings = monitoring_settings(params).get("denial")
    if not settings:
        raise ValueError("params.yaml has no 'monitoring.denial' section")
    return settings


# ---- the month's data -----------------------------------------------------------------------------------------------
def _month_labels(stream_dir: Path, periods: list[str]) -> pd.DataFrame:
    frames = [pd.read_parquet(stream_dir / p / "labels.parquet") for p in periods
              if (stream_dir / p / "labels.parquet").exists()]
    if not frames:
        return pd.DataFrame(columns=["swipe_id", "denied", "label_available_date", "service_date"])
    return pd.concat(frames, ignore_index=True)


def delay_labels(labels: pd.DataFrame, share: float, extra_days: int, seed: int) -> pd.DataFrame:
    """late_labels: a seeded ``share`` of the labels arrives ``extra_days`` later."""
    out = labels.copy()
    if out.empty or share <= 0:
        return out
    chosen = np.random.default_rng(seed).random(len(out)) < float(share)
    out.loc[chosen, "label_available_date"] = out.loc[chosen, "label_available_date"] + pd.Timedelta(
        days=int(extra_days))
    return out


def flip_concept(frame: pd.DataFrame, category: str, seed: int) -> pd.DataFrame:
    """concept_drift on labelled rows: ``category`` denials become rare (5% of its rate) and the largest other
    category is denied at ``category``'s former rate, whatever the features say (features unchanged)."""
    out = frame.copy()
    labelled = out[LABEL_COLUMN].notna()
    is_flip = labelled & (out["service_category"] == category)
    others = out.loc[labelled & ~is_flip, "service_category"]
    if not is_flip.any() or others.empty:
        return out
    major = others.value_counts().idxmax()
    is_major = labelled & (out["service_category"] == major)
    flip_rate = float(out.loc[is_flip, LABEL_COLUMN].mean())
    rng = np.random.default_rng(seed)
    out.loc[is_flip, LABEL_COLUMN] = (rng.random(int(is_flip.sum())) < flip_rate * 0.05).astype(float)
    out.loc[is_major, LABEL_COLUMN] = (rng.random(int(is_major.sum())) < flip_rate).astype(float)
    return out


def month_frame(stream_dir, period: str, *, performance_months: int, scenario: dict, seed: int) -> pd.DataFrame:
    """Featurised swipes of the last ``performance_months`` months up to ``period``, as known at its last day.

    Columns: FEATURE_COLUMNS, swipe_id, service_date, ``denied`` (null unless the label arrived by as_of) and
    ``in_month`` (service date inside ``period``: the rows data drift is measured on)."""
    from nsh_pipeline.modeling.features import build_training_frame
    from nsh_pipeline.stream.feed import as_of_date, available_periods, load_feed, month_bounds

    stream_dir = Path(stream_dir)
    if not stream_dir.exists() or period not in available_periods(stream_dir):
        raise DenialSetupError(f"{stream_dir / period} not found: run the feed stage (stream.feed) for {period}")
    as_of = as_of_date(period)
    first = str(pd.Period(period, freq="M") - (int(performance_months) - 1))
    window_periods = [p for p in available_periods(stream_dir) if first <= p <= period]

    tables = load_feed(stream_dir, period)
    swipes = tables["swipes"]
    swipes["status"] = swipes["status"].fillna("Approved")    # unlabelled: kept as rows, never counted as denials
    try:
        frame = build_training_frame(tables).drop(columns=[LABEL_COLUMN])
    except KeyError as err:                     # a source column of a feature is not in the month's feed
        raise DenialSchemaError(period, missing=_missing_columns(err)) from err
    absent = [c for c in FEATURE_COLUMNS if c not in frame.columns]
    if absent:
        raise DenialSchemaError(period, missing=absent)
    start, _ = month_bounds(first)
    _, end = month_bounds(period)
    frame = frame[(frame["service_date"] >= start) & (frame["service_date"] <= end)].copy()

    labels = _month_labels(stream_dir, window_periods)
    if {"share", "extra_delay_days"} <= set(scenario):
        labels = delay_labels(labels, float(scenario.get("share", 0)), int(scenario.get("extra_delay_days", 0)),
                              period_seed(seed, period, "late_labels"))
    labels = labels[labels["label_available_date"] <= as_of].set_index("swipe_id")
    frame[LABEL_COLUMN] = frame["swipe_id"].map(labels[LABEL_COLUMN]).astype(float)
    month_start, _ = month_bounds(period)
    frame["in_month"] = frame["service_date"] >= month_start
    month_rows = frame[frame["in_month"]]
    empty = [c for c in FEATURE_COLUMNS if len(month_rows) and month_rows[c].isna().all()]
    raw_month = int((swipes["service_date"] >= month_start).sum() if "service_date" in swipes else 0)
    if empty or (raw_month and month_rows.empty):
        raise DenialSchemaError(period, empty=empty, unfeaturised=0 if empty else raw_month)

    if scenario.get("flip_category"):
        frame = flip_concept(frame, scenario["flip_category"], period_seed(seed, period, "concept_drift"))
    if "amount_multiplier" in scenario or "category_shift" in scenario:
        month = frame["in_month"]
        shifted = shift_frame(frame.loc[month], scenario, period_seed(seed, period, "data_shift"))
        for column in ("amount_usd", "service_category"):
            frame.loc[month, column] = shifted[column]
    return frame.reset_index(drop=True)


# ---- drift ----------------------------------------------------------------------------------------------------------
def _categorical(values) -> pd.Series:
    return pd.Series(values).astype("object").where(pd.notna(values), "<null>").astype(str)


def feature_drift(reference: pd.DataFrame, current: pd.DataFrame, settings: dict) -> dict:
    calendar = set(settings.get("calendar_features") or [])
    psi, ks, categorical, drifted, why = {}, {}, {}, [], {}
    for feature in NUMERIC_FEATURES:
        psi[feature] = stats.psi(reference[feature], current[feature], int(settings["psi_bins"]))
        ks[feature] = stats.ks(reference[feature], current[feature])
        hit_psi = psi[feature] is not None and psi[feature] > float(settings["psi_threshold"])
        hit_ks = (ks[feature]["p_value"] is not None and ks[feature]["p_value"] < float(settings["ks_p_value"])
                  and ks[feature]["statistic"] > float(settings["ks_min_statistic"]))
        if (hit_psi or hit_ks) and feature not in calendar:
            drifted.append(feature)
            why[feature] = f"PSI {psi[feature]:.2f}" if hit_psi else f"KS {ks[feature]['statistic']:.2f}"
    for feature in CATEGORICAL_FEATURES:
        ref, cur = _categorical(reference[feature]), _categorical(current[feature])
        chi = stats.chi2(ref, cur)
        js = stats.js_distance(stats.distribution(ref), stats.distribution(cur))
        categorical[feature] = {"chi2_p_value": chi["p_value"], "js_distance": js}
        if (chi["p_value"] is not None and chi["p_value"] < float(settings["chi2_p_value"])
                and js is not None and js > float(settings["js_threshold"]) and feature not in calendar):
            drifted.append(feature)
            why[feature] = f"JS {js:.2f}"
    counted = [f for f in FEATURE_COLUMNS if f not in calendar]
    share = round(len(drifted) / len(counted), 4) if counted and len(current) else 0.0
    return {"psi": psi, "ks": ks, "categorical": categorical, "drifted_features": drifted, "share_drifted": share,
            "n_features": len(counted), "not_counted": sorted(calendar), "why": why,
            "reference_rows": len(reference), "current_rows": len(current)}


# ---- performance ----------------------------------------------------------------------------------------------------
def production_threshold(model, metadata: dict, training_dir) -> float:
    for source in (metadata, metadata.get("validation_metrics") or {}, metadata.get("test_metrics") or {}):
        if source.get("threshold") is not None:
            return float(source["threshold"])
    from nsh_pipeline.modeling.dataset import load_split
    from nsh_pipeline.modeling.select import best_f1_threshold
    validation = load_split("validation", training_dir)
    return best_f1_threshold(validation[LABEL_COLUMN].astype(int),
                             model.predict_proba(validation[FEATURE_COLUMNS])[:, 1])


def performance(model, frame: pd.DataFrame, threshold: float, min_labels: int) -> dict:
    from nsh_pipeline.modeling.select import evaluate
    labelled = frame[frame[LABEL_COLUMN].notna()]
    out = {"pr_auc": None, "recall": None, "precision": None, "f1": None, "labels_available": int(len(labelled)),
           "threshold": round(float(threshold), 6), "positive_rate": None}
    if len(labelled) < int(min_labels) or labelled[LABEL_COLUMN].nunique() < 2:
        return out
    y = labelled[LABEL_COLUMN].astype(int)
    metrics = evaluate(y, model.predict_proba(labelled[FEATURE_COLUMNS])[:, 1], threshold)
    out.update({k: round(metrics[k], 4) for k in ("pr_auc", "recall", "precision", "f1", "positive_rate")})
    return out


def model_version(params: dict, metadata: dict, explicit: str | None) -> str | None:
    if explicit:
        return explicit
    pointer = Path((params.get("registry") or {}).get("production_file") or "registry/production.json")
    if pointer.exists():
        record = json.loads(pointer.read_text(encoding="utf-8"))
        if record.get("version"):
            return str(record["version"])
    return metadata.get("version") or (f"{metadata.get('model_name')}@{metadata.get('created_at')}"
                                       if metadata.get("model_name") else None)


# ---- decision -------------------------------------------------------------------------------------------------------
WARNING_PREFIX = "Warning: "


def decide(settings: dict, drift: dict, perf: dict) -> tuple[list[str], bool]:
    """(reasons, retrain). Reasons starting with "Warning: " are shown but never trigger a retrain (decision 135).

    Performance: a PR-AUC drop of more than max_pr_auc_drop below the production model's own test PR-AUC; an
    absolute floor min_pr_auc is a safety minimum only. Data drift: any counted numeric feature with PSI >=
    psi_severe, or share_drifted >= share_threshold; PSI in [psi_warn, psi_severe) is a warning.
    """
    triggers, warnings = [], []
    if perf["pr_auc"] is not None:
        baseline, current = perf["baseline_pr_auc"], perf["pr_auc"]
        if baseline is not None and baseline - current > float(settings["max_pr_auc_drop"]):
            triggers.append(f"PR-AUC fell {baseline - current:.2f} (from {baseline:.2f} on the production model's "
                            f"test split to {current:.2f}), more than {float(settings['max_pr_auc_drop']):.2f}.")
        elif current < float(settings["min_pr_auc"]):
            triggers.append(f"PR-AUC {current:.2f} is below the safety minimum {float(settings['min_pr_auc']):.2f} "
                            f"(production model: {baseline:.2f} on its test split).")
    calendar = set(drift.get("not_counted") or [])
    psi = {f: v for f, v in (drift.get("psi") or {}).items() if v is not None and f not in calendar}
    severe = sorted(f for f, v in psi.items() if v >= float(settings["psi_severe"]))
    warn = sorted(f for f, v in psi.items() if float(settings["psi_warn"]) <= v < float(settings["psi_severe"]))
    if severe:
        listed = ", ".join(f"{f} (PSI {psi[f]:.2f})" for f in severe)
        triggers.append(f"Severe drift from the training split: {listed} at or above PSI "
                        f"{float(settings['psi_severe']):.2f}.")
    if drift["share_drifted"] >= float(settings["share_threshold"]) and drift["drifted_features"]:
        listed = ", ".join(f"{f} ({drift['why'][f]})" for f in drift["drifted_features"])
        triggers.append(f"{len(drift['drifted_features'])} of {drift['n_features']} features drifted from the "
                        f"training split (share {drift['share_drifted']:.0%} >= "
                        f"{float(settings['share_threshold']):.0%}): {listed}.")
    if warn:
        listed = ", ".join(f"{f} (PSI {psi[f]:.2f})" for f in warn)
        warnings.append(f"{WARNING_PREFIX}moderate drift from the training split: {listed}, between PSI "
                        f"{float(settings['psi_warn']):.2f} and {float(settings['psi_severe']):.2f}; no retrain.")
    return triggers + warnings, bool(triggers)


def run_denial_monitoring(params: dict, period: str, scenario: str | None = None, out_dir=None,
                          model_version_override: str | None = None, *, stream_dir=None, training_dir=None,
                          model_dir=None) -> dict:
    """Run the denial checks for ``period`` under ``scenario``, write decision.json and return it."""
    settings = denial_settings(params)
    scenario = scenario or params["stream"]["scenario"]
    if scenario not in scenario_names(params):
        raise ValueError(f"unknown scenario {scenario!r}; expected one of {scenario_names(params)}")
    check_period(period)
    scenario_cfg = scenario_settings(params, scenario)
    seed = int(monitoring_settings(params).get("seed", 42))
    out_dir = Path(out_dir or settings["out_dir"])
    stream_dir = Path(stream_dir or (params.get("data_feed") or {}).get("out_dir", "data/stream"))
    training_dir = Path(training_dir or (params.get("training_data") or {}).get("out_dir", "data/training"))
    model_dir = Path(model_dir or Path((params.get("model") or {}).get("models_dir", "models")) / "best")
    for path, what in ((training_dir / "train.parquet", "training split (dvc repro / stream.window)"),
                       (model_dir / "model.joblib", "production model (models/best)")):
        if not path.exists():
            raise DenialSetupError(f"{path} not found: the {what} is needed")

    from nsh_pipeline.modeling.artifacts import load_model
    from nsh_pipeline.modeling.dataset import load_split
    model, metadata = load_model(model_dir)
    try:
        frame = month_frame(stream_dir, period, performance_months=int(settings["performance_months"]),
                            scenario=scenario_cfg, seed=seed)
    except DenialSchemaError as err:
        err.decision = write_schema_error(err, params, metadata, model_version_override, scenario, out_dir)
        raise
    reference = load_split("train", training_dir)
    current = frame[frame["in_month"]]
    drift = feature_drift(reference, current, settings)
    report = drift_report(reference[FEATURE_COLUMNS], current[FEATURE_COLUMNS], numeric=NUMERIC_FEATURES,
                          categorical=CATEGORICAL_FEATURES, path=out_dir / period / "evidently_data_drift.html") \
        if len(current) else {"evidently_report": "unavailable", "evidently_reason": "no swipes in the month"}
    drift.update(report)

    threshold = production_threshold(model, metadata, training_dir)
    perf = performance(model, frame, threshold, int(settings["min_labels"]))
    test = load_split("test", training_dir)
    from nsh_pipeline.modeling.select import evaluate
    perf["baseline_pr_auc"] = round(evaluate(test[LABEL_COLUMN].astype(int),
                                             model.predict_proba(test[FEATURE_COLUMNS])[:, 1], threshold)["pr_auc"], 4)
    from nsh_pipeline.stream.feed import as_of_date
    perf["as_of"] = as_of_date(period).date().isoformat()
    perf["window"] = sorted({str(pd.Period(d, freq="M")) for d in frame["service_date"].dt.tz_convert(None)})

    decision = empty_denial_decision(period, model_version(params, metadata, model_version_override), scenario,
                                     status="ok")
    full = perf["pr_auc"] is not None
    decision.update(decision_type="full" if full else "drift_only", data_drift=drift, performance=perf)
    decision["reasons"], decision["retrain"] = decide(settings, drift, perf)
    decision["notes"] = [] if full else [
        f"{perf['labels_available']} labels available by {perf['as_of']} (min_labels {settings['min_labels']}): "
        "drift-only decision, performance not judged."]
    path = out_dir / period / "decision.json"
    write_json(decision, path)
    logger.info("Wrote %s: scenario %s, %s decision, retrain %s", path, scenario, decision["decision_type"],
                decision["retrain"])
    for reason in decision["reasons"]:
        logger.info("  - %s", reason)
    return decision


def write_schema_error(err: DenialSchemaError, params: dict, metadata: dict, model_version_override: str | None,
                       scenario: str, out_dir: Path) -> dict:
    """decision.json for a month the model cannot be scored on: status schema_error, retrain false, the reason."""
    decision = empty_denial_decision(err.period, model_version(params, metadata, model_version_override), scenario,
                                     status="schema_error")
    decision.update(decision_type="schema_error", retrain=False, reasons=[err.reason],
                    schema_error={"missing_columns": err.missing, "empty_columns": err.empty,
                                  "expected_features": list(FEATURE_COLUMNS)})
    path = out_dir / err.period / "decision.json"
    write_json(decision, path)
    logger.error("Wrote %s: %s", path, err.reason)
    return decision


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Denial-model monitoring for one month -> decision.json")
    parser.add_argument("--period", required=True, help="YYYY-MM")
    parser.add_argument("--scenario", default=None, help="default: params stream.scenario")
    parser.add_argument("--model-version", default=None, help="default: the registry's production version")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--out-dir", default=None, help="default: params monitoring.denial.out_dir")
    parser.add_argument("--stream-dir", default=None, help="default: params data_feed.out_dir")
    parser.add_argument("--training-dir", default=None, help="default: params training_data.out_dir")
    parser.add_argument("--model-dir", default=None, help="default: params model.models_dir/best")
    return parser


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    try:
        run_denial_monitoring(load_params(args.params), args.period, args.scenario, args.out_dir, args.model_version,
                              stream_dir=args.stream_dir, training_dir=args.training_dir, model_dir=args.model_dir)
    except (DenialSetupError, ValueError, FileNotFoundError) as err:
        logger.error("%s", err)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
