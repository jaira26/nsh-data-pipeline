"""Lineage-based PHI rule (decision 97) and small-cell suppression (decision 98)."""
import pytest

from nsh_pipeline.guard.execute import execute
from nsh_pipeline.guard.sql import analyze, validate

MEMBERS_WITH_MANY_DENIALS = (
    "WITH d AS (SELECT member_id, COUNT(*) AS denials FROM swipes_view WHERE status = 'Denied' GROUP BY member_id) "
    "SELECT COUNT(*) AS members FROM d WHERE denials > 2")

ALLOWED = {
    "members_with_more_than_two_denials": MEMBERS_WITH_MANY_DENIALS,
    "per_client_distinct_members": "WITH d AS (SELECT member_id, client_id, COUNT(*) AS denials FROM swipes_view "
                                   "WHERE status = 'Denied' GROUP BY member_id, client_id) "
                                   "SELECT client_id, COUNT(DISTINCT member_id) AS members FROM d WHERE denials > 2 "
                                   "GROUP BY client_id",
    "join_on_member_id": "SELECT m.coverage_tier, COUNT(*) AS swipes FROM swipes_view s JOIN members_view m "
                         "ON s.member_id = m.member_id GROUP BY m.coverage_tier",
    "is_not_null": "SELECT COUNT(*) AS swipes FROM swipes_view WHERE member_id IS NOT NULL",
    "count_distinct_in_output": "SELECT client_id, COUNT(DISTINCT member_id) AS members FROM swipes_view "
                                "GROUP BY client_id",
    "count_column": "SELECT COUNT(member_id) AS members FROM members_view",
    "order_by_phi_inside_subquery": "SELECT COUNT(*) AS n FROM (SELECT member_id FROM swipes_view "
                                    "ORDER BY member_id LIMIT 10) t",
    "group_by_phi_in_cte": "WITH per_member AS (SELECT member_id, SUM(amount_usd) AS spend FROM swipes_view "
                           "GROUP BY member_id) SELECT AVG(spend) AS avg_spend_usd FROM per_member",
}

REJECTED = {
    "literal_member_lookup": ("SELECT service_date, amount_usd FROM swipes_view WHERE member_id = 'm-1001'",
                              "GUARD-PHI-002"),
    "literal_lookup_inside_cte": ("WITH x AS (SELECT amount_usd FROM swipes_view WHERE member_id = 'm-1001') "
                                  "SELECT SUM(amount_usd) AS total FROM x", "GUARD-PHI-002"),
    "member_id_in_output": ("SELECT member_id, COUNT(*) AS n FROM swipes_view GROUP BY member_id", "GUARD-PHI-001"),
    "phi_through_cte_alias": ("WITH x AS (SELECT member_id AS who FROM swipes_view) SELECT who FROM x",
                              "GUARD-PHI-001"),
    "phi_through_derived_table": ("SELECT t.m FROM (SELECT member_id AS m FROM swipes_view) t", "GUARD-PHI-001"),
    "phi_through_union": ("SELECT status FROM swipes_view UNION SELECT member_id FROM members_view",
                          "GUARD-PHI-001"),
    "phi_through_scalar_subquery": ("SELECT (SELECT MAX(member_id) FROM swipes_view) AS m", "GUARD-PHI-001"),
    "max_returns_a_member_id": ("SELECT client_id, MAX(member_id) AS last_member FROM swipes_view GROUP BY client_id",
                                "GUARD-PHI-001"),
    "string_agg_lists_members": ("SELECT client_id, STRING_AGG(member_id, ',') AS who FROM swipes_view "
                                 "GROUP BY client_id", "GUARD-PHI-001"),
    "concat_keeps_phi": ("SELECT 'id:' || member_id AS label FROM members_view", "GUARD-PHI-001"),
    "top_level_order_by": ("SELECT status FROM swipes_view ORDER BY member_id", "GUARD-PHI-001"),
}


@pytest.mark.parametrize("name", list(ALLOWED))
def test_phi_may_be_used_inside_the_query(name, internal, layer, settings):
    verdict = validate(ALLOWED[name], internal, layer, settings=settings)
    assert verdict.ok, verdict.reasons


@pytest.mark.parametrize("name", list(REJECTED))
def test_phi_never_reaches_the_result_or_a_literal(name, internal, layer, settings):
    sql, rule_id = REJECTED[name]
    verdict = validate(sql, internal, layer, settings=settings)
    assert not verdict.ok and rule_id in verdict.rule_ids, verdict.reasons


def test_members_with_more_than_two_denials_runs_and_counts_people(internal, layer, loose_settings, con):
    result = execute(MEMBERS_WITH_MANY_DENIALS, internal, layer, con, settings=loose_settings)
    assert result.status == "ok" and result.columns == ["members"] and result.rows[0][0] > 0
    assert analyze(MEMBERS_WITH_MANY_DENIALS, internal, layer, settings=loose_settings).outputs[0][1].person


def test_small_cells_are_suppressed_and_noted(internal, layer, settings, loose_settings, con):
    sql = "SELECT client_id, coverage_tier, COUNT(*) AS members FROM members_view GROUP BY client_id, coverage_tier"
    full = execute(sql, internal, layer, con, settings=loose_settings)
    guarded = execute(sql, internal, layer, con, settings=settings)
    assert guarded.status == "ok"
    assert all(row[2] >= settings["min_cell_size"] for row in guarded.rows)
    assert guarded.suppressed_rows == len(full.rows) - len(guarded.rows) > 0
    assert any(f.rule_id == "RESULT-CELL-001" for f in guarded.findings)
    assert any("suppressed" in note for note in guarded.notes)


def test_person_counts_from_count_columns_and_grain_views_are_flagged(internal, layer, settings):
    sql = ("SELECT p.client_id, SUM(p.members) AS member_months, COUNT(*) AS months FROM pmpm_monthly p "
           "GROUP BY p.client_id")
    flags = dict(analyze(sql, internal, layer, settings=settings).outputs)
    assert flags["member_months"].person and not flags["months"].person


def test_counts_that_are_not_people_are_not_suppressed(internal, layer, settings, con):
    sql = ("SELECT client_id, status, service_category, COUNT(*) AS swipes FROM swipes_view "
           "GROUP BY client_id, status, service_category")
    result = execute(sql, internal, layer, con, settings=settings)
    assert result.status == "ok" and result.suppressed_rows == 0
    assert any(row[3] < settings["min_cell_size"] for row in result.rows)  # small, but swipes are not people
