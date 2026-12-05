"""The built-in SQL guard and tenant scoping."""
import pytest

from nsh_pipeline.nl2sql.contracts import UserContext
from nsh_pipeline.nl2sql.safety import check_sql, guard, scoped_connection


@pytest.mark.parametrize("sql", [
    "SELECT status, COUNT(*) AS n FROM swipes_view GROUP BY status",
    "WITH a AS (SELECT client_id FROM swipes_view) SELECT * FROM a",
    "SELECT s.amount_usd FROM swipes_view s JOIN clients_view c ON s.client_id = c.client_id",
    "SELECT * FROM clients_view",
])
def test_allowed(sql, layer):
    result = check_sql(sql, layer)
    assert result.passed, result.reasons


@pytest.mark.parametrize("sql, reason", [
    ("DELETE FROM swipes_view", "only SELECT"),
    ("SELECT 1; SELECT 2", "exactly one statement"),
    ("SELECT * FROM base.swipes", "schema-qualified"),
    ("SELECT * FROM meta.build_info", "schema-qualified"),
    ("SELECT * FROM read_csv('/etc/passwd')", "table functions"),
    ("SELECT member_id FROM swipes_view", "PHI"),
    ("SELECT COUNT(DISTINCT member_id) FROM members_view", "PHI"),
    ("SELECT * FROM members_view", "SELECT *"),
    ("SELECT * FROM (SELECT * FROM swipes_view) t", "SELECT *"),
    ("SELECT * FROM nowhere", "not a governed view"),
    ("SELEC nonsense", "does not parse"),
    ("", "empty"),
])
def test_blocked(sql, reason, layer):
    result = check_sql(sql, layer)
    assert not result.passed and any(reason in r for r in result.reasons), result.reasons


def test_guard_result_shape(layer):
    out = guard("SELECT 1 AS x", layer, UserContext()).as_dict()
    assert out == {"verdict": "pass", "reasons": [], "tables": [], "source": "nl2sql.safety"}


def test_broker_sees_only_their_clients(warehouse_path, layer, client_ids):
    mine = client_ids[0]
    con = scoped_connection(warehouse_path, layer, UserContext(role="broker", client_ids=(mine,)))
    try:
        for view in layer.views():
            tenant = layer.view(view).tenant_column
            seen = {r[0] for r in con.execute(f"SELECT DISTINCT {tenant} FROM {view}").fetchall()}
            assert seen <= {mine}, view
    finally:
        con.close()
    internal = scoped_connection(warehouse_path, layer, UserContext())
    try:
        assert internal.execute("SELECT COUNT(DISTINCT client_id) FROM swipes_view").fetchone()[0] == len(client_ids)
    finally:
        internal.close()


def test_scope_needs_client_ids_and_a_warehouse(warehouse_path, layer, tmp_path):
    with pytest.raises(PermissionError):
        scoped_connection(warehouse_path, layer, UserContext(role="client"))
    with pytest.raises(FileNotFoundError):
        scoped_connection(tmp_path / "missing.duckdb", layer, UserContext())
