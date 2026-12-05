"""Execution-time limits in guard.execute: a query timeout and a fetch cap, independent of the LIMIT rewrite."""
import time

import pytest

from nsh_pipeline.guard import sql as guard_sql
from nsh_pipeline.guard.execute import QueryTimeout, execute, run_limited
from nsh_pipeline.guard.settings import guard_settings

SLOW = ("SELECT COUNT(*) AS n FROM swipes_view a, swipes_view b, swipes_view c "
        "WHERE md5(a.status || b.status || c.service_category || a.amount_usd || b.amount_usd) < '0'")


def test_params_carry_both_limits(repo_params):
    guard = repo_params["guard"]
    assert guard["row_cap"] >= 1 and guard["query_timeout_seconds"] > 0


def test_a_non_positive_timeout_is_rejected(repo_params):
    bad = dict(repo_params, guard=dict(repo_params["guard"], query_timeout_seconds=0))
    with pytest.raises(ValueError, match="query_timeout_seconds"):
        guard_settings(bad)


def test_a_slow_query_is_stopped_and_reported_as_failed(internal, layer, loose_settings, con):
    quick = dict(loose_settings, query_timeout_seconds=0.3)
    started = time.monotonic()
    result = execute(SLOW, internal, layer, con, settings=quick)
    assert time.monotonic() - started < 10
    assert result.status == "failed" and result.rows == []
    assert "RESULT-TIMEOUT-001" in result.rule_ids and "query_timeout_seconds" in result.reasons[0]
    assert con.execute("SELECT 1").fetchone() == (1,)          # the connection is still usable


def test_a_fast_query_is_not_affected_by_the_timer(internal, layer, loose_settings, con):
    result = execute("SELECT COUNT(*) AS n FROM swipes_view", internal, layer, con,
                     settings=dict(loose_settings, query_timeout_seconds=0.3))
    time.sleep(0.4)                                           # let the (cancelled) timer's deadline pass
    assert result.status == "ok" and con.execute("SELECT 2").fetchone() == (2,)


def test_run_limited_fetches_at_most_the_cap(con):
    result, truncated = run_limited(con, "SELECT * FROM swipes_view", timeout_seconds=5, row_cap=7)
    assert truncated and result["row_count"] == 7
    exact, cut = run_limited(con, "SELECT * FROM swipes_view LIMIT 7", timeout_seconds=5, row_cap=7)
    assert not cut and exact["row_count"] == 7


def test_run_limited_raises_query_timeout(con):
    with pytest.raises(QueryTimeout):
        run_limited(con, SLOW, timeout_seconds=0.3, row_cap=10)


def test_row_cap_holds_even_if_the_limit_rewrite_is_skipped(internal, layer, loose_settings, con, monkeypatch):
    monkeypatch.setattr(guard_sql, "enforce_limit", lambda tree, cap: (tree, None))   # simulate a rewrite gap
    capped = dict(loose_settings, row_cap=25)
    result = execute("SELECT status, amount_usd FROM swipes_view", internal, layer, con, settings=capped)
    assert "LIMIT" not in result.sql_executed.upper()
    assert result.status == "ok" and result.row_count == 25
    assert "RESULT-LIMIT-001" in result.rule_ids and any("row_cap" in n for n in result.notes)
