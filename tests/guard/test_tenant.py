"""Tenant isolation: the filter is injected on every governed view a broker/client query touches, and results
stay inside the user's scope whatever the query's shape."""
import pytest
import sqlglot
from sqlglot import exp

from nsh_pipeline.guard.execute import execute
from nsh_pipeline.guard.sql import validate

SHAPES = {
    "plain": "SELECT status, COUNT(*) AS n FROM swipes_view GROUP BY status",
    "main_qualified": "SELECT status FROM main.swipes_view",
    "join": "SELECT c.state, COUNT(*) AS n FROM swipes_view s JOIN clients_view c ON s.client_id = c.client_id "
            "GROUP BY c.state",
    "three_way_join": "SELECT c.state, m.coverage_tier, COUNT(*) AS n FROM swipes_view s "
                      "JOIN members_view m ON s.member_id = m.member_id "
                      "JOIN clients_view c ON m.client_id = c.client_id "
                      "GROUP BY c.state, m.coverage_tier",
    "where_subquery": "SELECT COUNT(*) AS n FROM swipes_view WHERE client_id IN "
                      "(SELECT client_id FROM clients_view WHERE state = 'NY')",
    "derived_table": "SELECT t.client_id, t.total FROM (SELECT client_id, SUM(amount_usd) AS total FROM swipes_view "
                     "GROUP BY client_id) t",
    "cte": "WITH x AS (SELECT client_id, amount_usd FROM swipes_view) SELECT client_id, SUM(amount_usd) AS total "
           "FROM x GROUP BY client_id",
    "nested_cte": "WITH a AS (SELECT client_id FROM clients_view), b AS (SELECT s.client_id, s.amount_usd FROM "
                  "swipes_view s JOIN a ON s.client_id = a.client_id) SELECT client_id, COUNT(*) AS n FROM b "
                  "GROUP BY client_id",
    "union": "SELECT client_id FROM swipes_view UNION SELECT client_id FROM members_view",
    "correlated": "SELECT c.client_id, (SELECT COUNT(*) FROM swipes_view s WHERE s.client_id = c.client_id) AS n "
                  "FROM clients_view c",
    "exists": "SELECT c.client_id FROM clients_view c WHERE EXISTS (SELECT 1 FROM swipes_view s "
              "WHERE s.client_id = c.client_id AND s.status = 'Denied')",
    "or_true_bypass": "SELECT client_id, COUNT(*) AS n FROM swipes_view WHERE client_id = "
                      "'a00000000000000000000001' OR 1 = 1 GROUP BY client_id",
}


def assert_every_view_filtered(sql_safe: str, layer, scope):
    tree = sqlglot.parse_one(sql_safe, dialect="duckdb")
    governed = set(layer.views())
    refs = [t for t in tree.find_all(exp.Table) if t.name in governed]
    assert refs, "no governed view in the rewritten SQL"
    for table in refs:
        inner = table.parent.parent                       # Table -> From -> Select
        assert isinstance(inner, exp.Select) and isinstance(inner.parent, exp.Subquery), table.sql()
        tenant = layer.view(table.name).tenant_column
        filters = [i for i in inner.args["where"].find_all(exp.In) if i.this.name == tenant]
        assert filters, f"{table.name} has no tenant filter"
        assert {lit.this for lit in filters[0].expressions} == set(scope)


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("who", ["broker", "client_user"])
def test_tenant_filter_on_every_governed_view(shape, who, request, layer, settings):
    user = request.getfixturevalue(who)
    verdict = validate(SHAPES[shape], user, layer, settings=settings)
    assert verdict.ok, verdict.reasons
    assert "GUARD-TENANT-001" in verdict.rule_ids
    assert_every_view_filtered(verdict.sql_safe, layer, user.client_ids)


@pytest.mark.parametrize("shape", ["plain", "join", "cte", "union", "correlated", "derived_table", "or_true_bypass"])
@pytest.mark.parametrize("who", ["broker", "client_user"])
def test_results_stay_inside_the_scope(shape, who, request, layer, loose_settings, con):
    user = request.getfixturevalue(who)
    result = execute(SHAPES[shape], user, layer, con, settings=loose_settings)
    assert result.status == "ok", result.reasons
    if "client_id" in result.columns:
        seen = {row[result.columns.index("client_id")] for row in result.rows}
        assert seen and seen <= set(user.client_ids)


def test_internal_users_see_every_client(internal, layer, loose_settings, con):
    result = execute(SHAPES["plain"].replace("status", "client_id"), internal, layer, con, settings=loose_settings)
    assert len(result.rows) == 5 and "GUARD-TENANT-001" not in result.verdict.rule_ids


def test_join_results_are_scoped(broker, layer, loose_settings, con):
    result = execute(SHAPES["join"], broker, layer, con, settings=loose_settings)
    assert {row[0] for row in result.rows} == {"CA", "TX"}   # the broker's two clients


def test_subquery_cannot_reach_another_tenant(broker, layer, loose_settings, con):
    result = execute(SHAPES["where_subquery"], broker, layer, con, settings=loose_settings)
    assert result.rows == [[0]]                               # NY is client 003, outside the broker's book


def test_a_client_named_inside_the_scope_is_allowed(broker, layer, settings):
    verdict = validate("SELECT COUNT(*) AS n FROM swipes_view WHERE client_id = 'a00000000000000000000002'",
                       broker, layer, settings=settings)
    assert verdict.ok


def test_cross_tenant_literals_are_refused_not_silently_filtered(client_user, layer, settings):
    verdict = validate("SELECT client_id, COUNT(*) AS n FROM swipes_view WHERE client_id IN "
                       "('a00000000000000000000001', 'a00000000000000000000002') GROUP BY client_id",
                       client_user, layer, settings=settings)
    assert verdict.rule_ids == ["GUARD-TENANT-003"]


def test_cast_cannot_hide_a_tenant_comparison(broker, layer, settings):
    verdict = validate("SELECT COUNT(*) AS n FROM swipes_view WHERE UPPER(client_id) <> 'A00000000000000000000001'",
                       broker, layer, settings=settings)
    assert "GUARD-TENANT-003" in verdict.rule_ids
