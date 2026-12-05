"""Execution accuracy: does an answer's result equal the golden expected result, within tolerance?

    match, reason = compare_results(columns, rows, expected, tolerance)

Rules (decision 120):
    columns   matched by name when the answer has the same column names (any order); otherwise by position when it
              has the same number of columns (aliases differ, values decide). Extra or missing columns never match.
    rows      the row count must be equal. With ``order_matters`` rows are compared in order; without it they are
              compared as a multiset: both sides are sorted, compared pairwise, and if that fails each expected
              row is matched to a distinct answer row within tolerance (float noise can reorder a sort).
    values    numbers (int/float/Decimal, not bool) are equal when |a - b| <= max(abs, rel * |expected|), plus 1e-12
              for float noise; None equals only None; everything else (strings, dates, bools) is compared by its
              string form.
Tolerance keys come from the question (``tolerance``) with params.yaml -> evals.default_tolerance for missing ones.
"""
from __future__ import annotations

import json
import math
from decimal import Decimal

FLOAT_SLACK = 1e-12   # binary float noise: 0.1421 - 0.142 is 1.0000000000000056e-04, still "within 0.0001"


def _is_number(value) -> bool:
    return isinstance(value, (int, float, Decimal)) and not isinstance(value, bool)


def values_equal(actual, expected, abs_tol: float, rel_tol: float) -> bool:
    if actual is None or expected is None:
        return actual is None and expected is None
    if _is_number(actual) and _is_number(expected):
        a, e = float(actual), float(expected)
        if math.isnan(a) or math.isnan(e):
            return math.isnan(a) and math.isnan(e)
        return abs(a - e) <= max(abs_tol, rel_tol * abs(e)) + FLOAT_SLACK * max(1.0, abs(e))
    if _is_number(actual) != _is_number(expected) or isinstance(actual, bool) != isinstance(expected, bool):
        return False
    return str(actual) == str(expected)


def rows_equal(actual: list, expected: list, abs_tol: float, rel_tol: float) -> bool:
    return len(actual) == len(expected) and all(values_equal(a, e, abs_tol, rel_tol) for a, e in zip(actual, expected))


def _sort_key(row: list) -> tuple:
    """Numbers sort as numbers, None first, everything else by its JSON text."""
    return tuple((0, 0.0, "") if v is None else (1, float(v), "") if _is_number(v)
                 else (2, 0.0, json.dumps(v, default=str)) for v in row)


def align_columns(columns: list[str], rows: list[list], expected_columns: list[str]) -> list[list] | None:
    """The answer's rows with columns in the expected order, or None when the columns cannot be aligned."""
    if list(columns) == list(expected_columns):
        return rows
    if len(columns) != len(expected_columns):
        return None
    lowered = [c.lower() for c in columns]
    if sorted(lowered) == sorted(c.lower() for c in expected_columns) and len(set(lowered)) == len(lowered):
        order = [lowered.index(c.lower()) for c in expected_columns]
        return [[row[i] for i in order] for row in rows]
    return rows                                                    # same width, other names: compare by position


def _multiset_equal(actual: list[list], expected: list[list], abs_tol: float, rel_tol: float) -> bool:
    a_sorted, e_sorted = sorted(actual, key=_sort_key), sorted(expected, key=_sort_key)
    if all(rows_equal(a, e, abs_tol, rel_tol) for a, e in zip(a_sorted, e_sorted)):
        return True
    unused = list(range(len(a_sorted)))
    for e in e_sorted:
        hit = next((i for i in unused if rows_equal(a_sorted[i], e, abs_tol, rel_tol)), None)
        if hit is None:
            return False
        unused.remove(hit)
    return True


def compare_results(columns: list[str], rows: list[list], expected: dict, tolerance: dict | None = None,
                    default_tolerance: dict | None = None) -> tuple[bool, str]:
    """(match, reason). ``expected`` = {columns, rows, row_count}; reason is "match" or why it differs."""
    tol = dict(default_tolerance or {})
    tol.update({k: v for k, v in (tolerance or {}).items() if v is not None})
    abs_tol, rel_tol = float(tol.get("abs", 0.0)), float(tol.get("rel", 0.0))
    order_matters = bool(tol.get("order_matters", False))

    exp_columns, exp_rows = list(expected["columns"]), [list(r) for r in expected["rows"]]
    aligned = align_columns(list(columns), [list(r) for r in rows], exp_columns)
    if aligned is None:
        return False, f"columns differ: {len(columns)} returned, {len(exp_columns)} expected"
    if len(aligned) != len(exp_rows):
        return False, f"row count differs: {len(aligned)} returned, {len(exp_rows)} expected"
    if any(len(r) != len(exp_columns) for r in aligned):
        return False, "ragged rows"
    if order_matters:
        for i, (a, e) in enumerate(zip(aligned, exp_rows)):
            if not rows_equal(a, e, abs_tol, rel_tol):
                return False, f"row {i} differs (order matters)"
        return True, "match"
    if _multiset_equal(aligned, exp_rows, abs_tol, rel_tol):
        return True, "match"
    return False, "values differ"
