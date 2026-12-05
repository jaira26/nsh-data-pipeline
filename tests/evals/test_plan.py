"""Plan accuracy: the engine's intent against golden_plan."""
import copy

import pytest

from nsh_pipeline.evals.plan import plan_differences, plan_matches

GOLDEN = {"views": ["swipes_view", "clients_view"], "metrics": ["denial_rate"], "dimensions": ["clients_view.state"],
          "filters": ["status = 'Denied'"], "time_range": {"column": "service_date", "start": "2025-04-01",
                                                          "end": "2025-06-30"},
          "order_by": ["denial_rate desc"], "limit": 5}


def test_same_plan_matches():
    assert plan_matches(copy.deepcopy(GOLDEN), GOLDEN)


def test_normalisation():
    intent = {"views": ["clients_view", "SWIPES_VIEW"], "metrics": ["Denial_Rate"], "dimensions": ["state"],
              "filters": ['status="denied"'], "time_range": {"column": "s.service_date", "start": "2025-04-01",
                                                             "end": "2025-06-30"},
              "order_by": ["denial_rate DESC"], "limit": 5, "extra": "ignored"}
    assert plan_differences(intent, GOLDEN) == []


@pytest.mark.parametrize("key, value", [
    ("views", ["swipes_view"]), ("metrics", ["swipe_count"]), ("dimensions", ["coverage_tier"]),
    ("filters", []), ("time_range", None), ("order_by", ["denial_rate"]), ("limit", 10),
])
def test_each_wrong_key_is_reported(key, value):
    intent = dict(copy.deepcopy(GOLDEN), **{key: value})
    assert plan_differences(intent, GOLDEN) == [key]


def test_order_and_limit_only_count_when_the_golden_plan_has_them():
    golden = {k: v for k, v in GOLDEN.items() if k not in ("order_by", "limit")}
    assert plan_matches(dict(copy.deepcopy(golden), order_by=["x"], limit=3), golden)
    assert plan_matches(dict(GOLDEN, order_by=["denial_rate desc"]), dict(GOLDEN, order_by=["denial_rate desc"]))
    assert plan_matches({**GOLDEN, "order_by": ["month"]}, {**GOLDEN, "order_by": ["month asc"]})


def test_no_intent_never_matches():
    assert plan_differences(None, GOLDEN) == ["no intent"]
    assert not plan_matches("SELECT 1", GOLDEN)


def test_null_time_ranges_match():
    golden = dict(GOLDEN, time_range=None)
    assert plan_matches(dict(golden), golden)
