"""Result checks (FR-7) and SQL hazards, as units and through guard.execute."""
from datetime import date

import pytest

from nsh_pipeline.guard import checks
from nsh_pipeline.guard.execute import execute
from nsh_pipeline.guard.lineage import ColInfo
from nsh_pipeline.guard.sql import analyze

USD = ColInfo(usd=True)
TENANT = ColInfo(tenant=True)
PLAIN = ColInfo()


# ---- units --------------------------------------------------------------------------------------------------------
def test_100x_money_outlier_is_flagged():
    rows = [[v] for v in (120.0, 95.5, 101.0, 130.25, 88.0, 15000.0)]  # ~136x the median
    findings = checks.money_check(["total_usd"], rows, [USD], 100, 5)
    assert [f.rule_id for f in findings] == ["RESULT-MONEY-001"] and findings[0].details["outliers"] == 1


def test_money_check_is_quiet_on_clean_values_and_short_columns():
    clean = [[v] for v in (120.0, 95.5, 101.0, 130.25, 88.0, 5000.0)]  # 50x the median: a big but real swipe
    assert checks.money_check(["total_usd"], clean, [USD], 100, 5) == []
    assert checks.money_check(["total_usd"], [[1.0], [500.0]], [USD], 100, 5) == []    # too few values to judge


def test_money_check_uses_the_name_when_lineage_is_missing():
    rows = [[v] for v in (10.0, 11.0, 12.0, 9.0, 10.5, 2000.0)]
    assert checks.money_check(["paid_usd"], rows, [PLAIN], 100, 5)


def test_out_of_range_client_count_is_flagged():
    rows = [[f"c{i}"] for i in range(61)]
    findings = checks.row_count_check(["client_id"], rows, [TENANT], max_clients=60, scope=None)
    assert [f.rule_id for f in findings] == ["RESULT-ROWS-001"]
    assert checks.row_count_check(["client_id"], rows[:60], [TENANT], max_clients=60, scope=None) == []


def test_client_count_value_above_the_book_is_flagged():
    findings = checks.row_count_check(["active_client_count"], [[700]], [PLAIN], max_clients=605, scope=None)
    assert findings and findings[0].details["limit"] == 605


def test_row_count_limit_for_a_scoped_user_is_the_scope():
    rows = [["a"], ["b"], ["c"]]
    assert checks.row_count_check(["client_id"], rows, [TENANT], max_clients=60, scope=("a", "b"))


def test_phi_values_are_found_by_pattern_and_by_name():
    columns, rows = ["note", "ok"], [["call 555-123-4567", "x"], ["ssn 123-45-6789", "y"]]
    assert [f.details["column"] for f in checks.phi_scan(columns, rows, [PLAIN, PLAIN], set())] == ["note"]
    assert checks.phi_scan(["date_of_birth"], [["1990-01-01"]], [PLAIN], set())
    assert checks.phi_scan(["member_id"], [["m-1"]], [PLAIN], {"member_id"})
    assert checks.phi_scan(["month"], [["2025-06-15"], ["2025-01-01"]], [PLAIN], set()) == []  # dates are not PHI


def test_tenant_scan_finds_clients_outside_the_scope():
    rows = [["a"], ["z"]]
    assert checks.tenant_scan(["client_id"], rows, [TENANT], ("a",), {"client_id"})[0].details["clients"] == 1
    assert checks.tenant_scan(["client_id"], rows, [TENANT], None, {"client_id"}) == []   # internal user


def test_null_join_keys_are_flagged():
    findings = checks.null_key_check(["client_id", "n"], [["a", 1], [None, 2]], [PLAIN, PLAIN], {"client_id"})
    assert [f.rule_id for f in findings] == ["RESULT-KEY-001"] and findings[0].details["nulls"] == 1


def test_control_total_reconciliation():
    columns, rows = ["total_usd"], [[600.0], [400.0]]
    assert checks.reconcile(columns, rows, checks.ControlTotal("total_usd", 1010.0)) == []          # within 1.5%
    off = checks.reconcile(columns, rows, checks.ControlTotal("total_usd", 1200.0, label="board baseline"))
    assert off[0].rule_id == "RESULT-CTRL-001" and "board baseline" in off[0].message
    assert checks.reconcile(columns, rows, checks.ControlTotal("missing", 1.0))[0].rule_id == "RESULT-CTRL-001"


def test_join_keys_come_from_the_layer_and_exclude_phi(layer):
    keys = checks.join_keys(layer)
    assert "client_id" in keys and "member_id" not in keys


# ---- through guard.execute ----------------------------------------------------------------------------------------
def test_execute_flags_a_100x_money_value(internal, layer, loose_settings, con):
    sql = ("SELECT client_id, CASE WHEN client_id = 'a00000000000000000000001' THEN SUM(amount_usd) * 1000 "
           "ELSE SUM(amount_usd) END AS total_usd FROM swipes_view GROUP BY client_id")
    result = execute(sql, internal, layer, con, settings=loose_settings)
    assert result.status == "ok" and "RESULT-MONEY-001" in result.rule_ids


def test_execute_flags_more_clients_than_expected(internal, layer, loose_settings, con):
    small_book = dict(loose_settings, max_client_rows=3)
    result = execute("SELECT client_id, COUNT(*) AS n FROM swipes_view GROUP BY client_id", internal, layer, con,
                     settings=small_book)
    assert result.status == "ok" and "RESULT-ROWS-001" in result.rule_ids


def test_execute_withholds_phi_looking_values(internal, layer, loose_settings, con):
    result = execute("SELECT '123-45-6789' AS reference", internal, layer, con, settings=loose_settings)
    assert result.status == "refused" and result.rows == [] and "RESULT-PHI-001" in result.rule_ids


def test_execute_reports_database_errors_as_failed(internal, layer, loose_settings, con):
    result = execute("SELECT COUNT(*) AS n FROM claims_view", internal, layer, con, settings=loose_settings)
    assert result.status == "failed" and "claims_view" in result.error and result.reasons == [result.error]


def test_execute_refuses_what_the_validator_rejects(internal, layer, loose_settings, con):
    result = execute("DROP VIEW swipes_view", internal, layer, con, settings=loose_settings)
    assert result.status == "refused" and result.sql_executed is None and result.reasons
    assert con.execute("SELECT COUNT(*) FROM swipes_view").fetchone()[0] > 0


def test_execute_reconciles_to_a_control_total(internal, layer, loose_settings, con):
    total = con.execute("SELECT SUM(amount_usd) FROM swipes_view").fetchone()[0]
    sql = "SELECT client_id, SUM(amount_usd) AS total_usd FROM swipes_view GROUP BY client_id"
    good = execute(sql, internal, layer, con, settings=loose_settings,
                   controls=(checks.ControlTotal("total_usd", total),))
    bad = execute(sql, internal, layer, con, settings=loose_settings,
                  controls=(checks.ControlTotal("total_usd", total * 1.2),))
    assert "RESULT-CTRL-001" not in good.rule_ids and "RESULT-CTRL-001" in bad.rule_ids


def test_amount_owed_via_the_full_swipe_asks_for_clarification(internal, layer, loose_settings, con):
    result = execute("SELECT SUM(denied_usd) AS amount_owed_usd FROM swipes_view", internal, layer, con,
                     settings=loose_settings)
    assert result.status == "clarify" and result.sql_executed is None and "owed" in result.reasons[0]


def test_denied_dollars_under_a_plain_name_run_normally(internal, layer, loose_settings, con):
    result = execute("SELECT SUM(denied_usd) AS denied_usd FROM swipes_view", internal, layer, con,
                     settings=loose_settings)
    assert result.status == "ok"


def test_pmpm_from_bill_lines_is_warned(internal, layer, settings):
    sql = ("SELECT billing_month, SUM(premium_usd) / SUM(member_count) AS premium_pmpm FROM bills_view "
           "GROUP BY billing_month")
    analysis = analyze(sql, internal, layer, settings=settings)
    findings = checks.sql_hazards(analysis.tree, analysis.outputs, analysis.views)
    assert [(f.rule_id, f.severity) for f in findings] == [("RESULT-HAZARD-001", "warn")]


@pytest.mark.parametrize("literal, provisional", [("2025-06-20", True), ("2025-04-01", False)])
def test_recent_dates_are_noted_as_provisional(literal, provisional, internal, layer, loose_settings, con):
    sql = f"SELECT COUNT(*) AS n FROM swipes_view WHERE service_date >= DATE '{literal}'"
    result = execute(sql, internal, layer, con, settings=loose_settings, as_of=date(2025, 6, 30))
    assert result.status == "ok"
    assert any("provisional" in n for n in result.notes) == provisional


def test_guarded_result_serialises(internal, layer, loose_settings, con):
    out = execute("SELECT status, COUNT(*) AS n FROM swipes_view GROUP BY status", internal, layer, con,
                  settings=loose_settings).to_dict()
    assert out["status"] == "ok" and out["row_count"] == len(out["rows"]) and "GUARD-LIMIT-001" in out["rule_ids"]
