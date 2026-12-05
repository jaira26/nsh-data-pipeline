"""Reply parsing, the prompt format shared with fine-tuning, and view retrieval."""
import json

import pytest

from nsh_pipeline.nl2sql import schema
from nsh_pipeline.nl2sql.parse import ParseError, parse_reply
from nsh_pipeline.nl2sql.prompt import PROMPT_VERSION, build_messages, repair_messages, reply_json


@pytest.mark.parametrize("text", [
    '{"action": "sql", "views": ["swipes_view"], "sql": "SELECT 1;"}',
    'Here you go:\n```json\n{"action": "sql", "views": ["swipes_view"], "sql": "SELECT 1"}\n```',
    'note {"broken" then {"action": "sql", "views": ["swipes_view"], "sql": "SELECT 1"} trailing',
])
def test_sql_reply_forms(text):
    intent = parse_reply(text)
    assert (intent.action, intent.sql) == ("sql", "SELECT 1")


def test_bare_sql_clarify_refuse_and_garbage():
    assert parse_reply("```sql\nSELECT 2;\n```").sql == "SELECT 2"
    assert parse_reply('{"action": "clarify", "clarification": "Which year?"}').clarification == "Which year?"
    assert parse_reply('{"action": "refuse", "reason": "PHI"}').reason == "PHI"
    assert parse_reply('{"sql": "WITH a AS (SELECT 1) SELECT * FROM a"}').action == "sql"
    with pytest.raises(ParseError):
        parse_reply("I cannot help with that")
    with pytest.raises(ParseError):
        parse_reply('{"action": "sql"}')


def test_messages_order_and_reply_format():
    examples = [{"question": "q1", "views": ["swipes_view"], "sql": "SELECT 1"}]
    history = [{"role": "user", "content": "best client?"}, {"role": "assistant", "content": "By which metric?"}]
    messages = build_messages("by denial rate", "VIEW swipes_view", glossary="- swipe: x", examples=examples,
                              history=history)
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert "VIEW swipes_view" in messages[0]["content"] and "Business terms" in messages[0]["content"]
    assert json.loads(messages[2]["content"]) == {"action": "sql", "views": ["swipes_view"], "sql": "SELECT 1"}
    assert messages[-1]["content"] == "by denial rate"
    assert repair_messages(messages, "bad", "boom")[-1]["content"].startswith("That query failed: boom")
    assert list(json.loads(reply_json({"action": "clarify", "clarification": "c", "extra": 1}))) == [
        "action", "clarification"]
    assert PROMPT_VERSION


def test_views_follow_glossary_and_metrics(layer):
    assert "swipes_view" in schema.select_views("What is the swipe denial rate by service category?", layer)
    assert "claims_view" in schema.select_views("How many claims were denied last month?", layer)
    assert schema.select_views("zzz qqq", layer) == layer.views()   # nothing matches: show every view
    assert len(schema.select_views("swipes claims tickets bills reserves members clients", layer, 3)) == 3
    assert "denial rate" in schema.glossary_text("What is the denial rate?", layer)


def test_schema_text_never_contains_phi(layer):
    text = layer.schema_context(layer.views())
    for view, columns in layer.phi_columns().items():
        for column in columns:
            assert f"  {column} " not in text, (view, column)
