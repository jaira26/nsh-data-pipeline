"""The two decision.json contracts (task assigner 4.3, 1.4 and 1.5).

LLM decision (reports/monitoring/<period>/decision.json, read by Hiral's monitor-and-retrain workflow):
    period, model, model_digest, prompt_version, scenario, status
    accuracy       {current, baseline, drop_points, plan_current, plan_baseline, plan_drop_points, n_questions,
                    split, baseline_source, success_rate}
    data_drift     {drifted, share_drifted, drifted_columns, n_columns, reference, tests, rows, notes, rolling,
                    evidently_report}: the month vs the production model's training window ``reference``
                   {start, end, source} decides; ``rolling`` {drifted, share_drifted, drifted_columns, n_columns,
                   reference_months, tests} is the month vs the months before it, reported only. scipy statistics
                   decide; evidently_report is the HTML path or "unavailable", with evidently_reason
    schema_drift   {drifted, missing_columns, added_columns, type_changes, missing_views}
    question_drift {drifted, js_distance, uncovered_share, domain_mix, reference_mix, n_questions, source}
    scenario_changes  what the scenario changed in the scenario connection (schema_change)
    retrain        bool
    reasons        readable sentences, one per triggered threshold ([] when retrain is false)

Denial decision (reports/monitoring/denial/<period>/decision.json, read by Kalpan's retraining.run). Keeps every
key the reverted PR #36 trigger read: period, model_version, retrain, reasons, performance.labels_available (int).
    period, model_version, scenario, status ("ok" | "schema_error"), decision_type ("full" | "drift_only" |
    "schema_error")
    data_drift   {psi: {feature: value}, ks: {feature: {statistic, p_value}},
                  categorical: {feature: {chi2_p_value, js_distance}},
                  drifted_features: [...], share_drifted, n_features, not_counted, why, reference_rows,
                  current_rows, evidently_report (+ evidently_reason when "unavailable")}
                 the month's features vs the phase-2 TRAIN split; calendar features are reported, not counted
    performance  {pr_auc, recall, precision, f1, labels_available, baseline_pr_auc, threshold, positive_rate,
                  as_of, window}: only labels with label_available_date <= as_of; metrics are null when
                 labels_available < monitoring.denial.min_labels (drift-only decision)
    notes        why a decision is drift-only
    schema_error {missing_columns, empty_columns, expected_features}: only when status is "schema_error" (a model
                 feature is missing from, or empty in, the month's data); retrain is false, reasons says why, and
                 the CLI exits 2
    retrain      bool
    reasons      readable sentences
"""
from __future__ import annotations

LLM_DECISION_FIELDS = ("period", "model", "accuracy", "data_drift", "schema_drift", "question_drift", "retrain",
                       "reasons")
DENIAL_DECISION_FIELDS = ("period", "model_version", "data_drift", "performance", "retrain", "reasons")
DENIAL_DRIFT_FIELDS = ("psi", "ks", "drifted_features", "share_drifted")
DENIAL_PERFORMANCE_FIELDS = ("pr_auc", "recall", "precision", "f1", "labels_available")
DECISION_TYPES = ("full", "drift_only", "schema_error")


def check_period(period: str) -> str:
    """'YYYY-MM' or ValueError."""
    parts = str(period).split("-")
    if len(parts) != 2 or len(parts[0]) != 4 or len(parts[1]) != 2 or not (1 <= int(parts[1]) <= 12):
        raise ValueError(f"period must be YYYY-MM, got {period!r}")
    return period


def empty_llm_decision(period: str, model: str | None, scenario: str = "baseline", status: str = "stub") -> dict:
    return {
        "status": status, "period": check_period(period), "scenario": scenario,
        "model": model, "model_digest": None, "prompt_version": None,
        "accuracy": {"current": None, "baseline": None, "drop_points": None, "plan_current": None,
                     "plan_baseline": None, "n_questions": 0},
        "data_drift": {"drifted": False, "share_drifted": None, "drifted_columns": [], "n_columns": 0,
                       "evidently_report": None},
        "schema_drift": {"drifted": False, "missing_columns": [], "added_columns": [], "type_changes": []},
        "question_drift": {"drifted": False, "js_distance": None, "uncovered_share": None, "domain_mix": {}},
        "retrain": False,
        "reasons": [],
    }


def empty_denial_decision(period: str, model_version: str | None, scenario: str = "baseline",
                          status: str = "stub") -> dict:
    return {
        "status": status, "period": check_period(period), "scenario": scenario,
        "model_version": model_version, "decision_type": "drift_only",
        "data_drift": {"psi": {}, "ks": {}, "categorical": {}, "drifted_features": [], "share_drifted": 0.0,
                       "evidently_report": None},
        "performance": {"pr_auc": None, "recall": None, "precision": None, "f1": None, "labels_available": 0,
                        "baseline_pr_auc": None, "threshold": None},
        "retrain": False,
        "reasons": [],
    }
