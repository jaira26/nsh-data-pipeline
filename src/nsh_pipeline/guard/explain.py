"""The guard's result in plain words, for people: ``plain_reasons`` in the guard dict the engines return.

    plain_reasons(guarded)  ->  ["That client is outside the clients you are allowed to see."]

One sentence per rule id the guard reported (guard.rules: ``plain``), in order and without repeats. The sentences
are fixed text: they never contain a value from the query (a client id, a column name), a database message or SQL.
``reasons`` keeps the precise text (for the LLM's one repair, the audit log and developers); the app shows
``plain_reasons`` when it is there and falls back to ``reasons`` when it is not (Kalpan's built-in nl2sql.safety
check has no rule ids, so it sends none).

    refused   the rules that stopped the query
    ok        what the guard changed or flagged on the way (tenant filter, row cap, hidden small groups, ...)
    clarify   the rules that need a clearer question, else one fixed sentence
    failed    the rule's sentence (a timeout) or one fixed sentence; the database's error never reaches it
"""
from __future__ import annotations

from nsh_pipeline.guard.rules import RULES

FAILED = "This question could not be answered from the data. The details are logged for the team."
CLARIFY = "A little more detail is needed to answer this question."


def sentences(rule_ids) -> list[str]:
    """The plain sentences of known, non-retired rule ids, in order, without repeats."""
    out: list[str] = []
    for rule_id in rule_ids or ():
        rule = RULES.get(rule_id)
        if rule and rule.plain and not rule.retired and rule.plain not in out:
            out.append(rule.plain)
    return out


def plain_reasons(guarded) -> list[str]:
    """``plain_reasons`` for a guard.execute result (anything with ``status`` and ``rule_ids``)."""
    status = getattr(guarded, "status", None)
    found = sentences(getattr(guarded, "rule_ids", ()))
    if status == "failed":
        return found or [FAILED]          # e.g. the timeout's own sentence; never the database's message
    if status == "clarify" and not found:
        return [CLARIFY]
    return found
