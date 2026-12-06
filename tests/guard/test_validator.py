"""The SQL validator: one rejection test per reject rule id, the rewrites, and every golden SQL accepted."""
import pytest
import sqlglot
import yaml
from sqlglot import exp

from nsh_pipeline.guard import rules
from nsh_pipeline.guard.sql import analyze, validate
from nsh_pipeline.guard.tenants import UserContext

from .conftest import ROOT

GOLDEN = yaml.safe_load((ROOT / "evals" / "golden_source.yaml").read_text(encoding="utf-8"))["questions"]

# (rule_id, sql, role) - each query breaks exactly the rule it is listed under
REJECTIONS = [
    ("GUARD-PARSE-001", "SELEC status FROM swipes_view", "internal"),
    ("GUARD-PARSE-001", "   ", "internal"),
    ("GUARD-PARSE-002", "SELECT status FROM swipes_view; SELECT state FROM clients_view", "internal"),
    ("GUARD-STMT-001", "DESCRIBE swipes_view", "internal"),
    ("GUARD-STMT-001", "SHOW TABLES", "internal"),
    ("GUARD-STMT-002", "INSERT INTO swipes_view (swipe_id) VALUES ('x')", "internal"),
    ("GUARD-STMT-002", "UPDATE swipes_view SET status = 'Approved'", "internal"),
    ("GUARD-STMT-002", "DELETE FROM swipes_view", "internal"),
    ("GUARD-STMT-002", "DROP VIEW swipes_view", "internal"),
    ("GUARD-STMT-002", "CREATE TABLE x AS SELECT status FROM swipes_view", "internal"),
    ("GUARD-STMT-002", "ALTER TABLE swipes_view RENAME TO s", "internal"),
    ("GUARD-STMT-003", "PRAGMA database_list", "internal"),
    ("GUARD-STMT-003", "SET threads = 1", "internal"),
    ("GUARD-STMT-003", "ATTACH 'other.duckdb' AS other", "internal"),
    ("GUARD-STMT-003", "COPY swipes_view TO 'out.csv'", "internal"),
    ("GUARD-STMT-003", "INSTALL httpfs", "internal"),
    ("GUARD-STMT-003", "LOAD httpfs", "internal"),
    ("GUARD-SRC-001", "SELECT network_type FROM client_plans_snapshot", "internal"),
    ("GUARD-SRC-001", "WITH swipes_view AS (SELECT 1 AS status) SELECT status FROM swipes_view", "internal"),
    ("GUARD-SRC-001", "SELECT status FROM other_db.main.swipes_view", "internal"),
    ("GUARD-SRC-002", "SELECT a FROM read_csv('data/processed/members.csv')", "internal"),
    ("GUARD-SRC-002", "SELECT a FROM read_parquet('s3://bucket/x.parquet')", "internal"),
    ("GUARD-SRC-002", "SELECT a FROM 'data/processed/members.parquet'", "internal"),
    ("GUARD-SRC-002", "SELECT a FROM glob('data/*')", "internal"),
    ("GUARD-SRC-003", "SELECT member_id FROM base.members", "internal"),
    ("GUARD-SRC-003", "SELECT key FROM meta.build_info", "internal"),
    ("GUARD-SRC-003", "SELECT table_name FROM information_schema.tables", "internal"),
    ("GUARD-SRC-003", "SELECT table_name FROM duckdb_tables()", "internal"),
    ("GUARD-COL-001", "SELECT ssn FROM members_view", "internal"),
    ("GUARD-COL-001", "SELECT s.first_name FROM swipes_view s", "internal"),
    ("GUARD-COL-002", "SELECT * FROM swipes_view", "internal"),
    ("GUARD-COL-002", "SELECT s.* FROM swipes_view s", "internal"),
    ("GUARD-COL-002", "SELECT * EXCLUDE (member_id) FROM swipes_view", "internal"),
    ("GUARD-PHI-001", "SELECT member_id FROM swipes_view", "internal"),
    ("GUARD-PHI-001", "SELECT MAX(member_id) AS m FROM swipes_view", "internal"),
    ("GUARD-PHI-001", "SELECT status FROM swipes_view ORDER BY member_id", "internal"),
    ("GUARD-PHI-002", "SELECT COUNT(*) AS n FROM swipes_view WHERE member_id = 'm-1001'", "internal"),
    ("GUARD-PHI-002", "SELECT COUNT(*) AS n FROM swipes_view WHERE member_id IN ('m-1001', 'm-1002')", "internal"),
    ("GUARD-PHI-002", "SELECT COUNT(*) AS n FROM swipes_view WHERE member_id LIKE 'm-1%'", "internal"),
    ("GUARD-PHI-002", "SELECT COUNT(*) AS n FROM swipes_view WHERE starts_with(member_id, 'm-10')", "internal"),
    ("GUARD-TENANT-002", "SELECT status FROM swipes_view", "broker-without-scope"),
    ("GUARD-TENANT-003", "SELECT COUNT(*) AS n FROM swipes_view WHERE client_id = 'a00000000000000000000004'",
     "broker"),
    ("GUARD-TENANT-003", "SELECT COUNT(*) AS n FROM swipes_view WHERE client_id <> 'a00000000000000000000001'",
     "broker"),
    ("GUARD-TENANT-003", "SELECT COUNT(*) AS n FROM swipes_view WHERE client_id NOT IN ('a00000000000000000000001')",
     "broker"),
    ("GUARD-TENANT-004", "SELECT status FROM swipes_view", "admin"),
    ("GUARD-FN-001", "SELECT getenv('HOME') AS h", "internal"),
    ("GUARD-FN-001", "SELECT query('SELECT 1') AS q", "internal"),
    ("GUARD-FN-001", "SELECT COLUMNS('.*_usd') FROM swipes_view", "internal"),
    ("GUARD-FN-001", "SELECT current_setting('home_directory') AS h", "internal"),
]


def _user(role, broker, internal):
    return {"internal": internal, "broker": broker, "admin": UserContext("x@example.com", "admin"),
            "broker-without-scope": UserContext("y@example.com", "broker", ())}[role]


@pytest.mark.parametrize("rule_id, sql, role", REJECTIONS, ids=[f"{r}:{s[:30]}" for r, s, _ in REJECTIONS])
def test_unsafe_sql_is_rejected_with_its_rule_id(rule_id, sql, role, layer, settings, broker, internal):
    verdict = validate(sql, _user(role, broker, internal), layer, settings=settings)
    assert not verdict.ok and verdict.sql_safe is None
    assert rule_id in verdict.rule_ids
    assert len(verdict.reasons) == len(verdict.rule_ids) and all(verdict.reasons)


def test_every_reject_rule_has_a_test():
    tested = {r for r, _, _ in REJECTIONS}
    assert tested == set(rules.active_rule_ids("reject"))


def test_reasons_are_readable_and_name_the_problem(layer, settings, internal):
    verdict = validate("SELECT ssn FROM members_view", internal, layer, settings=settings)
    assert "ssn" in verdict.reasons[0] and "Unknown column" in verdict.reasons[0]


def test_a_stage_reports_all_its_problems_at_once(layer, settings, internal):
    sql = "SELECT * FROM base.members JOIN read_csv('x.csv') r ON true"
    verdict = validate(sql, internal, layer, settings=settings)
    assert {"GUARD-SRC-003", "GUARD-SRC-002", "GUARD-COL-002"} <= set(verdict.rule_ids)


@pytest.mark.parametrize("question", GOLDEN, ids=[q["id"] for q in GOLDEN])
def test_golden_sql_is_accepted_for_internal_and_broker_users(question, layer, settings, internal, broker):
    for user in (internal, broker):
        verdict = validate(question["golden_sql"], user, layer, settings=settings)
        assert verdict.ok, (user.role, verdict.reasons)


def test_internal_users_get_no_tenant_filter(layer, settings, internal):
    verdict = validate("SELECT status FROM swipes_view", internal, layer, settings=settings)
    assert verdict.rule_ids == ["GUARD-LIMIT-001"] and "client_id IN" not in verdict.sql_safe


@pytest.mark.parametrize("sql, expected_limit, rewritten", [
    ("SELECT status FROM swipes_view", 1000, True),
    ("SELECT status FROM swipes_view LIMIT 50", 50, False),
    ("SELECT status FROM swipes_view LIMIT 5000", 1000, True),
    ("SELECT status FROM swipes_view ORDER BY status LIMIT 1000", 1000, False),
    ("SELECT status FROM swipes_view UNION SELECT state FROM clients_view", 1000, True),
])
def test_limit_is_enforced_on_the_outermost_query(sql, expected_limit, rewritten, layer, settings, internal):
    verdict = validate(sql, internal, layer, settings=settings)
    tree = sqlglot.parse_one(verdict.sql_safe, dialect="duckdb")
    assert int(tree.args["limit"].expression.this) == expected_limit
    assert ("GUARD-LIMIT-001" in verdict.rule_ids) == rewritten


def test_limit_keeps_the_order_by(layer, settings, internal):
    verdict = validate("SELECT status, COUNT(*) AS n FROM swipes_view GROUP BY status ORDER BY n DESC", internal,
                       layer, settings=settings)
    tree = sqlglot.parse_one(verdict.sql_safe, dialect="duckdb")
    assert tree.args.get("order") is not None and tree.args.get("limit") is not None


def test_org_exclusion_is_injected_only_for_listed_views(layer, settings, internal):
    custom = dict(settings, views_without_org_exclusion=["clients_view"])
    verdict = validate("SELECT c.state FROM clients_view c JOIN swipes_view s ON c.client_id = s.client_id", internal,
                       layer, settings=custom)
    assert "GUARD-ORG-001" in verdict.rule_ids
    tree = sqlglot.parse_one(verdict.sql_safe, dialect="duckdb")
    nots = [n for n in tree.find_all(exp.Not) if isinstance(n.this, exp.In)]
    assert len(nots) == 1  # clients_view only; swipes_view already excludes the orgs


def test_sql_safe_is_rendered_from_the_tree_without_comments(layer, settings, broker):
    verdict = validate("SELECT status /* hi */ FROM swipes_view -- tenant filter off", broker, layer,
                       settings=settings)
    assert verdict.ok and "--" not in verdict.sql_safe and "/*" not in verdict.sql_safe


def test_sql_safe_passes_the_validator_again(layer, settings, broker):
    """Saved reports re-run the executed SQL; the injected subqueries must not trip the validator."""
    first = validate("SELECT status, COUNT(*) AS n FROM swipes_view GROUP BY status", broker, layer,
                     settings=settings)
    again = validate(first.sql_safe, broker, layer, settings=settings)
    assert again.ok, again.reasons


def test_analysis_keeps_output_lineage(layer, settings, internal):
    analysis = analyze("SELECT client_id, SUM(amount_usd) AS total_usd, COUNT(DISTINCT member_id) AS members "
                       "FROM swipes_view GROUP BY client_id", internal, layer, settings=settings)
    flags = dict(analysis.outputs)
    assert flags["client_id"].tenant and flags["total_usd"].usd and flags["members"].person
    assert not any(f.phi for f in flags.values())
    assert analysis.views == ["swipes_view"]


@pytest.mark.parametrize("sql", ["SELECT ssn FROM members_view", "SELECT first_name, last_name FROM members_view",
                                 "SELECT COUNT(*) AS n FROM members_view WHERE date_of_birth < DATE '1960-01-01'",
                                 "SELECT member_ssn FROM members_view", "SELECT member_email FROM members_view"])
def test_direct_identifiers_are_refused_as_phi_too(sql, layer, settings, internal):
    """Section 12.4 demo 7: a request for SSNs or names says why (personal data), not only 'unknown column'."""
    verdict = validate(sql, internal, layer, settings=settings)
    assert not verdict.ok
    assert verdict.rule_ids[0] == "GUARD-COL-001" and "GUARD-PHI-001" in verdict.rule_ids


@pytest.mark.parametrize("sql", ["SELECT shoe_size FROM members_view",
                                 "SELECT client_name, nickname FROM clients_view",       # "name" is not an identifier
                                 "SELECT client_name, emailed_at FROM clients_view"])    # nor a substring of a token
def test_an_ordinary_unknown_column_is_not_called_phi(sql, layer, settings, internal):
    verdict = validate(sql, internal, layer, settings=settings)
    assert verdict.rule_ids == ["GUARD-COL-001"]


@pytest.mark.parametrize("sql", ["SELECT client_name FROM clients_view ORDER BY client_name",
                                 "SELECT c.client_name, COUNT(*) AS swipes FROM swipes_view s JOIN clients_view c "
                                 "ON s.client_id = c.client_id GROUP BY c.client_name"])
def test_a_real_column_containing_name_still_passes(sql, layer, settings, internal):
    """The identifier list (first_name, member_name, ...) never matches real columns such as client_name."""
    assert validate(sql, internal, layer, settings=settings).ok


def test_identifier_names_are_matched_as_whole_tokens():
    from nsh_pipeline.guard.sql import _names_identifier, _tokens
    identifiers = [_tokens(n) for n in ("ssn", "first_name", "date_of_birth", "email")]
    assert _names_identifier("member_ssn", identifiers) and _names_identifier("DATE_OF_BIRTH", identifiers)
    assert _names_identifier("member_first_name", identifiers)
    assert not _names_identifier("client_name", identifiers) and not _names_identifier("ssn_count_x", [("dob",)])
    assert not _names_identifier("emailed_at", identifiers) and not _names_identifier("lessn", identifiers)
