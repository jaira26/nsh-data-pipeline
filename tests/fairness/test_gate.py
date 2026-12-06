"""The gap gate on a known example: accuracy, gap, Fisher p, Bonferroni and every status."""
import pytest
from scipy.stats import fisher_exact

from nsh_pipeline.fairness import gate
from tests.fairness.conftest import record, records

SETTINGS = {"max_gap_pts": 15, "min_slice_size": 5, "alpha": 0.05}


@pytest.fixture
def known():
    """domain: a 1/10 right, b and c 10/10, d 3/3 (too small); phrasing: short 4/6 right, long 6/6."""
    domain = (records("a", 10, 1, domain="a") + records("b", 10, 10, domain="b") + records("c", 10, 10, domain="c")
              + records("d", 3, 3, domain="d"))
    phrasing = records("s", 6, 4, phrasing="short") + records("l", 6, 6, phrasing="long")
    return gate.audit({"domain": domain, "phrasing": phrasing}, SETTINGS)


def rows_of(audit):
    return {(row["dimension"], row["slice"]): row for row in audit["rows"]}


def test_accuracy_rest_and_gap(known):
    a = rows_of(known)[("domain", "a")]
    assert (a["n"], a["correct"], a["execution_accuracy"]) == (10, 1, 0.1)
    assert (a["rest_n"], a["rest_execution_accuracy"], a["gap_pts"]) == (23, 1.0, 90.0)
    b = rows_of(known)[("domain", "b")]
    assert b["rest_execution_accuracy"] == round(14 / 23, 4) and b["gap_pts"] == round((14 / 23 - 1) * 100, 2)
    assert a["wrong_ids"] == [f"a{i:02d}" for i in range(1, 10)]


def test_fisher_p_matches_scipy(known):
    a = rows_of(known)[("domain", "a")]
    expected = fisher_exact([[9, 1], [0, 23]], alternative="greater").pvalue
    assert a["p_value"] == pytest.approx(expected, rel=1e-3)
    short = rows_of(known)[("phrasing", "short")]
    assert short["p_value"] == pytest.approx(15 / 66, rel=1e-3)   # 2 wrong of 6 vs 0 of 6


def test_bonferroni_counts_judged_slices_only(known):
    assert known["gate"]["n_tests"] == 5                              # a, b, c, short, long (d is too small)
    assert known["gate"]["alpha_corrected"] == pytest.approx(0.01)
    assert known["gate"]["min_slice_size"] == 5 and known["gate"]["metric"] == "execution_accuracy"


def test_every_status(known):
    status = {key: row["status"] for key, row in rows_of(known).items()}
    assert status == {("domain", "a"): "flagged", ("domain", "b"): "ok", ("domain", "c"): "ok",
                      ("domain", "d"): "too_small", ("phrasing", "short"): "watch", ("phrasing", "long"): "ok"}
    assert rows_of(known)[("domain", "d")]["p_value"] is None


def test_flagged_slices_gaps_and_verdict(known):
    assert known["passed"] is False
    assert known["flagged_slices"] == [{"dimension": "domain", "slice": "a", "n": 10, "execution_accuracy": 0.1,
                                        "rest_execution_accuracy": 1.0, "gap_pts": 90.0,
                                        "p_value": rows_of(known)[("domain", "a")]["p_value"]}]
    assert known["gaps"]["domain"]["slice"] == "a" and known["gaps"]["domain"]["too_small"] == ["d"]
    assert known["gaps"]["phrasing"] | {"p_value": None} == {
        "gap_pts": 33.33, "slice": "short", "status": "watch", "slices_judged": 2, "too_small": [],
        "execution_accuracy": 0.6667, "rest_execution_accuracy": 1.0, "p_value": None}
    assert known["largest_gap"]["dimension"] == "domain" and known["largest_gap"]["gap_pts"] == 90.0


def test_gap_below_the_limit_is_ok_even_when_significant():
    many = records("x", 200, 170, phrasing="short") + records("y", 200, 199, phrasing="long")   # 85% vs 99.5%
    audit = gate.audit({"phrasing": many}, SETTINGS)
    short = rows_of(audit)[("phrasing", "short")]
    assert short["p_value"] < 1e-6 and short["gap_pts"] == 14.5 and short["status"] == "ok"
    assert audit["passed"]


def test_a_small_rest_is_not_judged():
    audit = gate.audit({"segment": records("n", 30, 30, segment="none") + records("v", 2, 0, segment="vip")},
                       SETTINGS)
    assert {row["slice"]: row["status"] for row in audit["rows"]} == {"none": "too_small", "vip": "too_small"}
    assert audit["passed"] and audit["largest_gap"] is None and audit["gate"]["n_tests"] == 1


def test_equal_accuracy_names_no_slice():
    audit = gate.audit({"phrasing": records("s", 6, 6, phrasing="short") + records("l", 6, 6, phrasing="long")},
                       SETTINGS)
    assert audit["gaps"]["phrasing"]["gap_pts"] == 0.0 and audit["gaps"]["phrasing"]["slice"] is None
    assert audit["largest_gap"] is None and audit["passed"]


def test_multi_label_rest_is_every_answer_outside_the_slice():
    both = [record(f"q{i}", i < 2, segment=["state", "vip"]) for i in range(6)]       # 2/6 right, in both slices
    plain = records("p", 6, 6, segment="none")
    rows = {row["slice"]: row for row in gate.slice_rows(both + plain, "segment", 5)}
    assert rows["state"]["n"] == rows["vip"]["n"] == 6 and rows["state"]["rest_n"] == 6
    assert rows["none"]["rest_execution_accuracy"] == round(2 / 6, 4)


def test_overall_and_plan_accuracy():
    answers = [record("q1", True, False), record("q2", False, False), record("q3", True, True)]
    assert gate.overall(answers) == {"n": 3, "correct": 2, "execution_accuracy": 0.6667, "plan_accuracy": 0.3333}
    assert gate.overall([]) == {"n": 0, "correct": 0, "execution_accuracy": None, "plan_accuracy": None}
