"""Drift statistics (scipy / numpy)."""
import numpy as np
import pytest

from nsh_pipeline.monitoring import stats

RNG = np.random.default_rng(11)
SAME_A, SAME_B = RNG.normal(100, 20, 800), RNG.normal(100, 20, 800)
SHIFTED = RNG.normal(180, 20, 800)


def test_ks_separates_shift_from_noise():
    assert stats.ks(SAME_A, SAME_B)["p_value"] > 0.05
    shifted = stats.ks(SAME_A, SHIFTED)
    assert shifted["p_value"] < 1e-10 and shifted["statistic"] > 0.5
    assert stats.ks([], SAME_A) == {"statistic": None, "p_value": None}


def test_chi2_on_category_counts():
    stable = stats.chi2(["a"] * 50 + ["b"] * 50, ["a"] * 48 + ["b"] * 52)
    moved = stats.chi2(["a"] * 50 + ["b"] * 50, ["a"] * 10 + ["b"] * 90)
    assert stable["p_value"] > 0.5 and moved["p_value"] < 0.001
    assert stats.chi2(["a", "a"], ["a"]) == {"statistic": 0.0, "p_value": 1.0}
    assert stats.chi2(["a", None, "a"], ["a", None, None])["p_value"] is not None    # null is a category


def test_psi():
    assert stats.psi(SAME_A, SAME_B, 10) < 0.1
    assert stats.psi(SAME_A, SHIFTED, 10) > 1.0
    assert stats.psi([5, 5, 5], [5, 5]) == 0.0
    assert stats.psi([], SAME_A) is None


def test_js_distance_and_distribution():
    p = stats.distribution(["a", "a", "b", "c"])
    assert p == {"a": 0.5, "b": 0.25, "c": 0.25}
    assert stats.js_distance(p, p) == 0.0
    assert stats.js_distance({"a": 1.0}, {"b": 1.0}) == pytest.approx(1.0)
    assert 0 < stats.js_distance(p, {"a": 0.25, "b": 0.25, "c": 0.5}) < 0.3
    assert stats.js_distance({}, p) is None
