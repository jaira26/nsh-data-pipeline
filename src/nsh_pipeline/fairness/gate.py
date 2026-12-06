"""Per-slice answer accuracy and the fairness gate (same rule as the phase-1 and phase-2 bias reports).

For every slice of every dimension, the answers in the slice are compared with the rest of that dimension's
answers (for segment, where a question can touch several segments, "the rest" = answers not in the slice):

    execution_accuracy   share of answers whose result matches the golden result (records' ``match``) - gated
    plan_accuracy        share whose plan matches the golden plan (``plan_match``) - reported only
    gap_pts              rest accuracy - slice accuracy, in percentage points (> 0: the slice is worse off)
    p_value              one-sided Fisher exact test: the slice has a higher share of wrong answers than the rest

A slice is judged when it and the rest each have at least min_slice_size answers. Status:
    flagged    judged, gap_pts > max_gap_pts and p_value < alpha / number of judged slices (Bonferroni)
    watch      judged and gap_pts > max_gap_pts, but not significant (too few answers to be sure)
    ok         judged, gap within the limit
    too_small  not judged (reported, never flagged)
The gate passes when no slice is flagged. ``gaps`` gives each dimension's largest gap (its worst judged slice)
and ``largest_gap`` the largest over all dimensions (None when no judged slice is below its rest).
"""
from __future__ import annotations

from nsh_pipeline.bias.metrics import one_sided_p

METRIC = "execution_accuracy"
METRIC_FIELDS = {"execution_accuracy": "match", "plan_accuracy": "plan_match"}
STATUSES = ("flagged", "watch", "ok", "too_small")
FLAG_FIELDS = ("dimension", "slice", "n", "execution_accuracy", "rest_execution_accuracy", "gap_pts", "p_value")


def _share(records: list[dict], field: str) -> float | None:
    return round(sum(1 for r in records if r.get(field)) / len(records), 4) if records else None


def _p(value: float) -> float:
    return float(f"{value:.4g}")


def overall(records: list[dict]) -> dict:
    return {"n": len(records), "correct": sum(1 for r in records if r.get("match")),
            **{metric: _share(records, field) for metric, field in METRIC_FIELDS.items()}}


def slice_rows(records: list[dict], dimension: str, min_slice_size: int) -> list[dict]:
    """One row per slice of ``dimension``: accuracy, the rest's accuracy, gap and Fisher p (before the gate)."""
    names = sorted({name for r in records for name in r["slices"][dimension]})
    rows = []
    for name in names:
        members = [r for r in records if name in r["slices"][dimension]]
        rest = [r for r in records if name not in r["slices"][dimension]]
        wrong = [r for r in members if not r.get("match")]
        rest_wrong = sum(1 for r in rest if not r.get("match"))
        accuracy, rest_accuracy = _share(members, "match"), _share(rest, "match")
        judged = len(members) >= min_slice_size and len(rest) >= min_slice_size
        rows.append({
            "dimension": dimension, "slice": name, "n": len(members), "correct": len(members) - len(wrong),
            "execution_accuracy": accuracy, "plan_accuracy": _share(members, "plan_match"),
            "rest_n": len(rest), "rest_execution_accuracy": rest_accuracy,
            "gap_pts": round((rest_accuracy - accuracy) * 100, 2) if rest else None,
            "p_value": _p(one_sided_p(len(wrong), len(members), rest_wrong, len(rest))) if judged else None,
            "judged": judged, "wrong_ids": sorted({r["id"] for r in wrong}),
        })
    return rows


def apply_gate(rows: list[dict], max_gap_pts: float, alpha: float) -> dict:
    """Set every row's status; return the gate settings with n_tests and the Bonferroni-corrected alpha."""
    n_tests = max(sum(1 for row in rows if row["judged"]), 1)
    corrected = alpha / n_tests
    for row in rows:
        if not row["judged"]:
            row["status"] = "too_small"
        elif row["gap_pts"] > max_gap_pts:
            row["status"] = "flagged" if row["p_value"] < corrected else "watch"
        else:
            row["status"] = "ok"
    return {"metric": METRIC, "max_gap_pts": float(max_gap_pts), "alpha": float(alpha), "n_tests": n_tests,
            "alpha_corrected": _p(corrected)}


def dimension_gap(rows: list[dict]) -> dict:
    """The dimension's largest gap among judged slices (None when none is judged). The slice furthest below the
    rest is named only when it really is below (gap_pts > 0); equal accuracy everywhere names no slice."""
    judged = [row for row in rows if row["judged"]]
    entry = {"gap_pts": None, "slice": None, "status": None, "slices_judged": len(judged),
             "too_small": [row["slice"] for row in rows if not row["judged"]]}
    if judged:
        worst = max(judged, key=lambda row: (row["gap_pts"], -row["p_value"], row["slice"]))
        entry["gap_pts"] = worst["gap_pts"]
        if worst["gap_pts"] > 0:
            entry.update(slice=worst["slice"], status=worst["status"], execution_accuracy=worst["execution_accuracy"],
                         rest_execution_accuracy=worst["rest_execution_accuracy"], p_value=worst["p_value"])
    return entry


def audit(records_by_dimension: dict[str, list[dict]], settings: dict) -> dict:
    """Slice rows, gate, per-dimension gaps, flagged slices and ``passed`` for already-labelled records.

    records_by_dimension: {dimension: the records that dimension is measured on}. settings: max_gap_pts,
    min_slice_size, alpha (params.yaml -> llm_fairness).
    """
    rows = [row for dimension, records in records_by_dimension.items()
            for row in slice_rows(records, dimension, int(settings["min_slice_size"]))]
    gate = apply_gate(rows, float(settings["max_gap_pts"]), float(settings["alpha"]))
    gate["min_slice_size"] = int(settings["min_slice_size"])
    by_dimension = {d: [row for row in rows if row["dimension"] == d] for d in records_by_dimension}
    gaps = {d: dimension_gap(dimension_rows) for d, dimension_rows in by_dimension.items()}
    measured = [{"dimension": d, **entry} for d, entry in gaps.items() if entry["slice"] is not None]
    largest = max(measured, key=lambda e: e["gap_pts"]) if measured else None
    flagged = [{key: row[key] for key in FLAG_FIELDS} for row in rows if row["status"] == "flagged"]
    return {"gate": gate, "rows": rows, "gaps": gaps, "largest_gap": largest, "flagged_slices": flagged,
            "passed": not flagged}
