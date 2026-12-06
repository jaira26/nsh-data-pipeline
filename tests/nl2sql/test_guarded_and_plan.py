"""The engine with Raj's guard (rewrite, tenant filter, result checks) and the plan reported in Answer.intent."""
import json

import pytest

from nsh_pipeline.config import load_params
from nsh_pipeline.evals.plan import plan_differences
from nsh_pipeline.guard.settings import guard_settings
from nsh_pipeline.nl2sql.contracts import UserContext
from nsh_pipeline.nl2sql.engine import NL2SQLEngine, raj_guard_settings
from nsh_pipeline.nl2sql.llm import FakeLLM
from nsh_pipeline.nl2sql.plan import extract_plan
from tests.nl2sql.conftest import DENIAL_SQL, sql_reply

INTERNAL = UserContext(user_id="a", role="internal")
PARAMS = load_params("params.yaml")


@pytest.fixture(scope="module")
def guard():
    return guard_settings(PARAMS)


def make(warehouse_path, layer, guard, replies):
    llm = FakeLLM(replies)
    return NL2SQLEngine(llm, layer, warehouse_path, guard_settings=guard), llm


def test_ok_through_rajs_guard(warehouse_path, layer, guard):
    engine, _ = make(warehouse_path, layer, guard, [sql_reply(DENIAL_SQL)])
    answer = engine.ask("denial rate by category", INTERNAL)
    assert answer.status == "ok" and answer.rows and answer.guard["source"] == "nsh_pipeline.guard"
    assert "LIMIT" in answer.sql_executed.upper() and answer.sql_generated == DENIAL_SQL   # rewritten by the guard
    assert answer.intent["dimensions"] == ["service_category"] and answer.intent["metrics"] == ["denial_rate"]
    assert answer.intent["order_by"] == ["denial_rate desc"] and answer.intent["model_views"] == ["swipes_view"]


def test_phi_and_writes_are_refused_without_repair(warehouse_path, layer, guard):
    for sql in ("SELECT member_id FROM swipes_view", "DELETE FROM swipes_view"):
        engine, llm = make(warehouse_path, layer, guard, [sql_reply(sql)])
        answer = engine.ask("x", INTERNAL)
        assert answer.status == "refused" and len(llm.calls) == 1 and answer.guard["verdict"] == "block"
        assert answer.guard["rule_ids"] and answer.reasons


def test_unknown_column_and_star_are_repaired(warehouse_path, layer, guard):
    for bad in ("SELECT no_such_column FROM swipes_view", "SELECT * FROM swipes_view"):
        engine, llm = make(warehouse_path, layer, guard, [sql_reply(bad), sql_reply(DENIAL_SQL)])
        answer = engine.ask("denial rate", INTERNAL)
        repair = llm.calls[1][-1]["content"]
        assert answer.status == "ok" and answer.attempts == 2 and repair.startswith("That query failed:")


def test_tenant_filter_is_injected_for_brokers(warehouse_path, layer, guard, client_ids):
    sql = "SELECT client_id, COUNT(*) AS swipes FROM swipes_view GROUP BY client_id"
    engine, _ = make(warehouse_path, layer, guard, lambda m: sql_reply(sql))
    answer = engine.ask("swipes by client", UserContext(role="broker", client_ids=(client_ids[0],)))
    assert answer.status == "ok" and {row[0] for row in answer.rows} <= {client_ids[0]}
    assert "GUARD-TENANT-001" in answer.guard["rule_ids"]


def test_timeouts_are_not_repaired(warehouse_path, layer, guard, monkeypatch):
    from nsh_pipeline.guard.execute import GuardedResult
    from nsh_pipeline.guard.sql import Verdict
    from nsh_pipeline.guard import checks

    engine, llm = make(warehouse_path, layer, guard, [sql_reply(DENIAL_SQL)] * 2)
    timeout = GuardedResult(status="failed", verdict=Verdict(ok=True, sql_safe=DENIAL_SQL), error="stopped",
                            findings=[checks.Finding("RESULT-TIMEOUT-001", "block", "stopped", {})])
    monkeypatch.setattr(engine, "_run_guarded", lambda sql, ctx: timeout)
    answer = engine.ask("slow", INTERNAL)
    assert answer.status == "failed" and len(llm.calls) == 1


def test_saved_reports_use_the_guard(warehouse_path, layer, guard):
    engine, _ = make(warehouse_path, layer, guard, [])
    assert engine.run_sql(DENIAL_SQL, INTERNAL).status == "ok"
    assert engine.run_sql("DROP TABLE swipes_view", INTERNAL).status == "refused"


def test_guard_settings_from_params():
    assert raj_guard_settings(PARAMS)["row_cap"] > 0
    assert raj_guard_settings({}) is None          # no guard section: the built-in check is used


def test_plan_extraction(layer):
    plan = extract_plan("SELECT c.state, AVG(CASE WHEN s.status = 'Denied' THEN 1.0 ELSE 0.0 END) AS denial_rate "
                        "FROM swipes_view s JOIN clients_view c ON s.client_id = c.client_id "
                        "WHERE s.service_date >= DATE '2025-04-01' AND s.service_date < DATE '2025-07-01' "
                        "AND s.is_debit_card GROUP BY c.state ORDER BY denial_rate DESC, c.state LIMIT 5", layer)
    assert plan == {"views": ["clients_view", "swipes_view"], "metrics": ["denial_rate"], "dimensions": ["state"],
                    "filters": ["is_debit_card"], "order_by": ["denial_rate desc"], "limit": 5,
                    "time_range": {"column": "service_date", "start": "2025-04-01", "end": "2025-06-30"}}
    monthly = extract_plan("SELECT CAST(date_trunc('month', service_date) AS DATE) AS month, COUNT(*) AS n "
                           "FROM swipes_view WHERE service_month = DATE '2025-06-01' GROUP BY 1", layer)
    assert monthly["dimensions"] == ["month"]
    assert extract_plan("SELEC broken", layer) is None


def test_golden_sql_matches_its_own_plan(questions_path, layer):
    questions = [json.loads(line) for line in open(questions_path)]
    matched = sum(not plan_differences(extract_plan(q["golden_sql"], layer), q["golden_plan"]) for q in questions)
    assert matched / len(questions) >= 0.85


def test_plain_reasons_flow_through_from_guarded(warehouse_path, layer, guard):
    """Raj's plain_reasons ride along in the guard dict; main's keys are unchanged. A request for an identifier
    such as ssn is refused without a repair (GUARD-PHI-001 is not repairable)."""
    from nsh_pipeline.guard import rules
    engine, llm = make(warehouse_path, layer, guard, [sql_reply("SELECT ssn FROM members_view")] * 2)
    answer = engine.ask("member SSNs", INTERNAL)
    assert answer.status == "refused" and len(llm.calls) == 1
    assert set(answer.guard) == {"verdict", "reasons", "notes", "rule_ids", "suppressed_rows", "source",
                                 "plain_reasons"}
    assert answer.guard["verdict"] == "block" and rules.plain("GUARD-PHI-001") in answer.guard["plain_reasons"]
    ok, _ = make(warehouse_path, layer, guard, [sql_reply(DENIAL_SQL)])
    assert ok.ask("denial rate", INTERNAL).guard["plain_reasons"] == [rules.plain("GUARD-LIMIT-001")]
