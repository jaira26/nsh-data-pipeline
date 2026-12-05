"""Answer.steps (the pipeline trace) and Answer.definitions (what the answer used), for the app's panels."""
import pytest

from nsh_pipeline.config import load_params
from nsh_pipeline.guard.settings import guard_settings
from nsh_pipeline.nl2sql.contracts import UserContext
from nsh_pipeline.nl2sql.engine import NL2SQLEngine
from nsh_pipeline.nl2sql.llm import FakeLLM
from tests.nl2sql.conftest import DENIAL_SQL, sql_reply

INTERNAL = UserContext(user_id="a", role="internal")


@pytest.fixture(scope="module")
def guard():
    return guard_settings(load_params("params.yaml"))


def names(answer):
    return [(s["step"], s["status"]) for s in answer.steps]


@pytest.mark.parametrize("use_guard", [True, False])
def test_ok_trace_and_definitions(warehouse_path, layer, guard, use_guard):
    engine = NL2SQLEngine(FakeLLM([sql_reply(DENIAL_SQL)]), layer, warehouse_path,
                          guard_settings=guard if use_guard else None)
    answer = engine.ask("What is the swipe denial rate by service category?", INTERNAL)
    assert names(answer) == [("understand", "done"), ("generate", "done"), ("validate", "pass"),
                             ("execute", "done")]
    understand = answer.steps[0]["detail"]
    assert "swipes_view" in understand["views"] and "denial rate" in understand["glossary_terms"]
    assert answer.steps[-1]["detail"]["rows"] == answer.row_count and answer.steps[-1]["ms"] >= 0
    if use_guard:
        assert "GUARD-LIMIT-001" in answer.steps[2]["detail"]["rule_ids"]       # the rewrite is shown
    metric = answer.definitions["metrics"][0]
    assert metric["name"] == "denial_rate" and metric["description"] and metric["view"] == "swipes_view"
    assert answer.definitions["views"][0]["name"] == "swipes_view" and answer.definitions["views"][0]["grain"]
    assert any(t["term"] == "denial rate" for t in answer.definitions["terms"])


def test_repair_is_visible(warehouse_path, layer, guard):
    engine = NL2SQLEngine(FakeLLM([sql_reply("SELECT nope FROM swipes_view"), sql_reply(DENIAL_SQL)]), layer,
                          warehouse_path, guard_settings=guard)
    answer = engine.ask("denial rate", INTERNAL)
    assert names(answer) == [("understand", "done"), ("generate", "done"), ("validate", "block"),
                             ("repair", "done"), ("generate", "done"), ("validate", "pass"), ("execute", "done")]
    assert answer.steps[2]["detail"]["reasons"] and "nope" in answer.steps[3]["detail"]["reason"]


def test_refusals_clarifications_and_failures(warehouse_path, layer, guard):
    engine = NL2SQLEngine(FakeLLM([{"action": "refuse", "reason": "PHI"}, {"action": "clarify",
                                                                           "clarification": "Which year?"},
                                   sql_reply("SELECT member_id FROM swipes_view"), "garbage", "garbage"]),
                          layer, warehouse_path, guard_settings=guard)
    assert names(engine.ask("ssn", INTERNAL))[-1] == ("generate", "done")
    assert engine.ask("best?", INTERNAL).steps[-1]["detail"]["action"] == "clarify"
    blocked = engine.ask("member ids", INTERNAL)
    assert names(blocked)[-1] == ("validate", "block") and blocked.status == "refused"
    failed = engine.ask("x", INTERNAL)
    assert failed.status == "failed" and names(failed)[-1] == ("generate", "failed")
    assert failed.definitions == {"metrics": [], "views": [], "terms": []}


def test_built_in_path_failures_and_saved_reports(warehouse_path, layer, guard):
    engine = NL2SQLEngine(FakeLLM([sql_reply("SELECT nope FROM swipes_view")] * 2), layer, warehouse_path)
    assert names(engine.ask("x", INTERNAL))[-1] == ("execute", "failed")
    saved = NL2SQLEngine(FakeLLM([]), layer, warehouse_path, guard_settings=guard).run_sql(DENIAL_SQL, INTERNAL)
    assert names(saved) == [("validate", "pass"), ("execute", "done")]


def test_trace_never_holds_row_values(warehouse_path, layer, guard):
    engine = NL2SQLEngine(FakeLLM([sql_reply(DENIAL_SQL)]), layer, warehouse_path, guard_settings=guard)
    answer = engine.ask("denial rate", INTERNAL)
    flat = str(answer.steps)
    assert not any(str(row[0]) in flat for row in answer.rows)
