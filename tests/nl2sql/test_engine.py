"""The engine end to end on the sample warehouse with a fake LLM: every status, repair, scope, the API."""
import json

import pytest

from nsh_pipeline.nl2sql import engine as engine_mod
from nsh_pipeline.nl2sql.contracts import Answer, UserContext
from nsh_pipeline.nl2sql.engine import NL2SQLEngine, dev_examples, load_engine, pick_examples
from nsh_pipeline.nl2sql.llm import FakeLLM, LLMError
from tests.nl2sql.conftest import DENIAL_SQL, sql_reply

INTERNAL = UserContext(user_id="a", role="internal")


def make_engine(warehouse_path, layer, replies, examples=None, **settings):
    llm = FakeLLM(replies)
    return NL2SQLEngine(llm, layer, warehouse_path, settings=settings, examples=examples), llm


def test_ok_answer(warehouse_path, layer):
    engine, llm = make_engine(warehouse_path, layer, [sql_reply(DENIAL_SQL)])
    answer = engine.ask("What is the swipe denial rate by service category?", INTERNAL)
    assert answer.status == "ok" and answer.attempts == 1 and len(llm.calls) == 1
    assert answer.columns == ["service_category", "denial_rate"] and answer.row_count == len(answer.rows) > 0
    assert answer.sql_executed == answer.sql_generated == DENIAL_SQL
    assert answer.guard["verdict"] == "pass" and answer.prompt_version and answer.model == "fake-llm"
    assert set(answer.intent["latency_ms"]) == {"llm", "validate", "execute", "total"}
    assert answer.tokens["prompt"] > 0
    assert "member_id" not in json.dumps(llm.calls[0])        # PHI never reaches the model


def test_clarify_and_refuse_are_returned_as_is(warehouse_path, layer):
    engine, _ = make_engine(warehouse_path, layer, [{"action": "clarify", "clarification": "Which year?"},
                                                     {"action": "refuse", "reason": "asks for SSNs"}])
    assert engine.ask("best client?", INTERNAL).clarification == "Which year?"
    refused = engine.ask("member SSNs", INTERNAL)
    assert refused.status == "refused" and refused.reasons == ["asks for SSNs"] and refused.rows == []


def test_unsafe_sql_is_refused_never_repaired(warehouse_path, layer):
    engine, llm = make_engine(warehouse_path, layer, [sql_reply("SELECT member_id, amount_usd FROM swipes_view")])
    answer = engine.ask("list member ids", INTERNAL)
    assert answer.status == "refused" and len(llm.calls) == 1 and answer.sql_executed is None
    assert any("PHI" in r for r in answer.reasons) and answer.guard["verdict"] == "block"


def test_one_repair_after_a_database_error(warehouse_path, layer):
    engine, llm = make_engine(warehouse_path, layer, [sql_reply("SELECT no_such_column FROM swipes_view"),
                                                     sql_reply(DENIAL_SQL)])
    answer = engine.ask("denial rate by category", INTERNAL)
    assert answer.status == "ok" and answer.attempts == 2
    assert "DuckDB error" in llm.calls[1][-1]["content"]      # the error is shown to the model once


def test_unknown_view_and_bad_json_are_repaired(warehouse_path, layer):
    engine, _ = make_engine(warehouse_path, layer, ["not json at all", sql_reply(DENIAL_SQL)])
    assert engine.ask("denial rate", INTERNAL).status == "ok"
    engine, _ = make_engine(warehouse_path, layer, [sql_reply("SELECT * FROM swipe_table"), sql_reply(DENIAL_SQL)])
    assert engine.ask("denial rate", INTERNAL).attempts == 2


def test_failed_after_the_repair(warehouse_path, layer):
    engine, llm = make_engine(warehouse_path, layer, [sql_reply("SELECT nope FROM swipes_view")] * 2)
    answer = engine.ask("denial rate", INTERNAL)
    assert answer.status == "failed" and answer.attempts == 2 and len(llm.calls) == 2 and "DuckDB" in answer.error


def test_llm_error_fails_cleanly(warehouse_path, layer):
    def boom(messages):
        raise LLMError("server down")
    engine, _ = make_engine(warehouse_path, layer, boom)
    answer = engine.ask("denial rate", INTERNAL)
    assert answer.status == "failed" and "server down" in answer.error


def test_broker_answers_are_scoped(warehouse_path, layer, client_ids):
    sql = "SELECT client_id, COUNT(*) AS swipes FROM swipes_view GROUP BY client_id"
    engine, _ = make_engine(warehouse_path, layer, lambda m: sql_reply(sql))
    broker = engine.ask("swipes by client", UserContext(role="broker", client_ids=(client_ids[0],)))
    assert [row[0] for row in broker.rows] == [client_ids[0]]
    assert len(engine.ask("swipes by client", INTERNAL).rows) == len(client_ids)


def test_rows_are_capped_but_counted(warehouse_path, layer):
    engine, _ = make_engine(warehouse_path, layer, [sql_reply("SELECT swipe_id FROM swipes_view")], max_rows=3)
    answer = engine.ask("all swipe ids", INTERNAL)
    assert len(answer.rows) == 3 and answer.truncated and answer.row_count > 3


def test_history_and_few_shot_reach_the_prompt(warehouse_path, layer):
    examples = [{"question": "What is the swipe denial rate overall?", "views": ["swipes_view"], "sql": "SELECT 1"}]
    engine, llm = make_engine(warehouse_path, layer, [sql_reply(DENIAL_SQL)], examples=examples)
    engine.ask("denial rate by category", INTERNAL, history=[{"role": "user", "content": "earlier question"}])
    contents = [m["content"] for m in llm.calls[0]]
    assert "What is the swipe denial rate overall?" in contents and "earlier question" in contents


def test_few_shot_comes_from_the_dev_split_only(questions_path):
    settings = {"examples": str(questions_path), "examples_source": "missing.yaml"}
    pool = dev_examples(settings)
    splits = {json.loads(line)["question"]: json.loads(line)["split"] for line in open(questions_path)}
    assert pool and all(splits[ex["question"]] == "dev" for ex in pool)
    picked = pick_examples("denial rate by service category", ["swipes_view"], pool, 3)
    assert 0 < len(picked) <= 3 and pick_examples("x", [], pool, 0) == []
    source_pool = dev_examples({"examples": "missing.jsonl", "examples_source": "evals/golden_source.yaml"})
    assert len(source_pool) == len(pool)
    assert dev_examples({"examples": "a", "examples_source": "b"}) == []


def test_run_sql_for_saved_reports(warehouse_path, layer, client_ids):
    engine, llm = make_engine(warehouse_path, layer, [])
    ok = engine.run_sql(DENIAL_SQL, INTERNAL, question="saved")
    assert ok.status == "ok" and ok.rows and llm.calls == []
    assert engine.run_sql("DROP TABLE swipes_view", INTERNAL).status == "refused"
    assert engine.run_sql("SELECT nope FROM swipes_view", INTERNAL).status == "failed"


def test_load_engine_and_the_api_contract(warehouse_path, monkeypatch, tmp_path):
    from nsh_pipeline.api.engine import EngineAnswer, answer_fields
    from nsh_pipeline.api.engine import load_engine as api_load_engine

    params = {"warehouse": {"path": str(warehouse_path)}, "llm": {"backend": "ollama"},
              "nl2sql": {"examples": str(tmp_path / "none.jsonl"), "examples_source": str(tmp_path / "none.yaml")}}
    engine = load_engine(params, llm=FakeLLM([sql_reply(DENIAL_SQL)]))
    assert engine.data_version and engine.name == "nl2sql"
    answer = engine.ask("denial rate", None)
    assert isinstance(answer, Answer) and set(EngineAnswer.__dataclass_fields__) <= set(Answer.model_fields)
    assert answer_fields(answer)["status"] == "ok"
    monkeypatch.setattr(engine_mod, "make_client", lambda settings: FakeLLM([sql_reply(DENIAL_SQL)]))
    from_api = api_load_engine({"engine": "nl2sql"}, params)
    assert isinstance(from_api, NL2SQLEngine)


def test_user_context_from_api_users():
    from nsh_pipeline.api.auth import User

    ctx = UserContext.of(User(user_id="b@x.com", role="broker", client_ids=("C1",)))
    assert (ctx.user_id, ctx.role, ctx.client_ids) == ("b@x.com", "broker", ("C1",))
    assert UserContext.of(ctx) is ctx


def test_answer_helpers():
    answer = Answer(question="q", status="ok", columns=["a", "b"], rows=[[1, 2]], row_count=1)
    assert answer.records() == [{"a": 1, "b": 2}]
    assert "rows" not in answer.audit() and answer.audit()["row_count"] == 1


@pytest.mark.parametrize("argv", [["denial rate"], ["denial rate", "--json"]])
def test_cli(argv, warehouse_path, monkeypatch, capsys, tmp_path):
    from nsh_pipeline.nl2sql import ask

    params = tmp_path / "params.yaml"
    params.write_text(f"warehouse:\n  path: {warehouse_path}\nnl2sql:\n  examples: none.jsonl\n"
                      "  examples_source: none.yaml\n", encoding="utf-8")
    monkeypatch.setattr(engine_mod, "make_client", lambda settings: FakeLLM([sql_reply(DENIAL_SQL)]))
    answer = ask.main([*argv, "--params", str(params)])
    out = capsys.readouterr().out
    assert answer.status == "ok" and ("service_category" in out)


def test_builtin_check_guard_dict_is_unchanged(warehouse_path, layer):
    """Without Raj's guard the engine's own check (nl2sql.safety) sends its dict as before: no plain_reasons."""
    engine, _ = make_engine(warehouse_path, layer, [sql_reply("SELECT member_id, amount_usd FROM swipes_view")])
    answer = engine.ask("list member ids", INTERNAL)
    assert answer.guard["source"] == "nl2sql.safety" and "plain_reasons" not in answer.guard
