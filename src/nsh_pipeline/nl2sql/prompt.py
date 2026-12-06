"""The versioned prompt. Fine-tuning builds its training examples with these same functions
(finetune.dataset), so the model is trained on exactly the format it sees at inference.

The model always replies with one JSON object:
    {"action": "sql", "views": [...], "sql": "SELECT ..."}
    {"action": "clarify", "clarification": "Which plan year?"}
    {"action": "refuse", "reason": "..."}
"""
from __future__ import annotations

import json

PROMPT_VERSION = "p1"

SYSTEM = """You translate questions about NSH's benefits data into one DuckDB SQL query.
Rules:
- Reply with ONE JSON object only: {"action": "sql", "views": [...], "sql": "..."}, or
  {"action": "clarify", "clarification": "<one short question>"} when the question is too ambiguous to answer, or
  {"action": "refuse", "reason": "..."} when it asks to change data, for personal identifiers (names, SSN, email,
  member ids) or for anything outside the views below.
- One read-only SELECT (WITH is allowed). Use ONLY the views and columns listed. Never use schema prefixes.
- Use the metric definitions given; name result columns in snake_case; add ORDER BY for ranked or monthly results
  and LIMIT for "top N" questions.
- Dates are DATE values; months are the first day of the month (DATE '2025-06-01')."""


def schema_block(schema_text: str, glossary: str = "") -> str:
    block = f"Views:\n{schema_text.rstrip()}"
    return block + (f"\n\nBusiness terms:\n{glossary}" if glossary else "")


def reply_json(intent: dict) -> str:
    """The assistant reply for a training example (same keys and order as at inference)."""
    keys = {"sql": ("action", "views", "sql"), "clarify": ("action", "clarification"),
            "refuse": ("action", "reason")}[intent["action"]]
    return json.dumps({k: intent[k] for k in keys}, ensure_ascii=False)


def build_messages(question: str, schema_text: str, *, glossary: str = "", examples: list[dict] = (),
                   history: list[dict] = ()) -> list[dict]:
    """System + schema, few-shot examples as earlier turns, the conversation so far, then the question.

    examples: [{"question", "views", "sql"}]; history: [{"role": "user"|"assistant", "content"}].
    """
    messages = [{"role": "system", "content": f"{SYSTEM}\n\n{schema_block(schema_text, glossary)}"}]
    for ex in examples:
        messages.append({"role": "user", "content": ex["question"]})
        messages.append({"role": "assistant", "content": reply_json(
            {"action": "sql", "views": list(ex["views"]), "sql": ex["sql"]})})
    for turn in history:
        if turn.get("role") in ("user", "assistant") and turn.get("content"):
            messages.append({"role": turn["role"], "content": str(turn["content"])})
    messages.append({"role": "user", "content": question})
    return messages


def repair_messages(messages: list[dict], bad_reply: str, error: str) -> list[dict]:
    """One repair turn: the failed reply and why it failed."""
    return [*messages, {"role": "assistant", "content": bad_reply},
            {"role": "user", "content": f"That query failed: {error}\nReply with the corrected JSON only."}]
