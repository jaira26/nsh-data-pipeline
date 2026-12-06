"""Result comparison for execution accuracy: row order, column order and float tolerance."""
from decimal import Decimal

import pytest

from nsh_pipeline.evals.compare import compare_results, values_equal

EXPECTED = {"columns": ["service_category", "denial_rate"],
            "rows": [["Dental", 0.142], ["Medical", 0.081], ["Vision", 0.12]], "row_count": 3}
TOL = {"abs": 0.0001, "rel": 0, "order_matters": False}


def test_identical_result_matches():
    assert compare_results(EXPECTED["columns"], EXPECTED["rows"], EXPECTED, TOL) == (True, "match")


def test_row_order_is_ignored_unless_it_matters():
    shuffled = [EXPECTED["rows"][2], EXPECTED["rows"][0], EXPECTED["rows"][1]]
    assert compare_results(EXPECTED["columns"], shuffled, EXPECTED, TOL)[0]
    ordered = dict(TOL, order_matters=True)
    match, reason = compare_results(EXPECTED["columns"], shuffled, EXPECTED, ordered)
    assert not match and "order matters" in reason


def test_column_order_is_ignored_when_names_match():
    swapped = [[rate, cat] for cat, rate in EXPECTED["rows"]]
    assert compare_results(["denial_rate", "service_category"], swapped, EXPECTED, TOL)[0]
    assert compare_results(["DENIAL_RATE", "Service_Category"], swapped, EXPECTED, TOL)[0]


def test_other_aliases_are_compared_by_position():
    assert compare_results(["category", "rate"], EXPECTED["rows"], EXPECTED, TOL)[0]
    swapped = [[rate, cat] for cat, rate in EXPECTED["rows"]]
    assert not compare_results(["rate", "category"], swapped, EXPECTED, TOL)[0]


def test_extra_or_missing_columns_never_match():
    extra = [row + [1] for row in EXPECTED["rows"]]
    match, reason = compare_results(EXPECTED["columns"] + ["n"], extra, EXPECTED, TOL)
    assert not match and "columns differ" in reason
    assert not compare_results(["service_category"], [[r[0]] for r in EXPECTED["rows"]], EXPECTED, TOL)[0]


def test_row_count_must_be_equal():
    match, reason = compare_results(EXPECTED["columns"], EXPECTED["rows"][:2], EXPECTED, TOL)
    assert not match and "row count" in reason


@pytest.mark.parametrize("value, match", [(0.14205, True), (0.1421, True), (0.1422, False)])
def test_absolute_tolerance(value, match):
    rows = [["Dental", value], ["Medical", 0.081], ["Vision", 0.12]]
    assert compare_results(EXPECTED["columns"], rows, EXPECTED, TOL)[0] is match


def test_relative_tolerance_scales_with_the_value():
    expected = {"columns": ["total_usd"], "rows": [[1_000_000.0]], "row_count": 1}
    assert compare_results(["total_usd"], [[1_000_400.0]], expected, {"abs": 0, "rel": 0.001})[0]
    assert not compare_results(["total_usd"], [[1_002_000.0]], expected, {"abs": 0, "rel": 0.001})[0]


def test_default_tolerance_fills_missing_keys():
    expected = {"columns": ["x"], "rows": [[1.0]], "row_count": 1}
    assert compare_results(["x"], [[1.0000005]], expected, {}, {"abs": 1e-6, "rel": 0})[0]
    assert not compare_results(["x"], [[1.0000005]], expected, {"abs": 0}, {"abs": 0, "rel": 0})[0]


def test_float_noise_that_reorders_a_sort_still_matches():
    expected = {"columns": ["k", "v"], "rows": [["a", 1.00000], ["a", 1.00004]], "row_count": 2}
    actual = [["a", 1.00005], ["a", 0.99999]]               # sorted pairwise these cross over
    assert compare_results(["k", "v"], actual, expected, {"abs": 0.0001})[0]


def test_values_equal_types():
    assert values_equal(None, None, 0, 0) and not values_equal(None, 0, 0, 0)
    assert values_equal(3, 3.0, 0, 0) and values_equal(Decimal("1.5"), 1.5, 0, 0)
    assert not values_equal(True, 1, 0, 0) and not values_equal("1", 1, 0, 0)
    assert values_equal("2025-06-01", "2025-06-01", 0, 0)
    assert values_equal(float("nan"), float("nan"), 0, 0)


def test_duplicate_rows_count_as_a_multiset():
    expected = {"columns": ["k"], "rows": [["a"], ["a"], ["b"]], "row_count": 3}
    assert not compare_results(["k"], [["a"], ["b"], ["b"]], expected, {})[0]
