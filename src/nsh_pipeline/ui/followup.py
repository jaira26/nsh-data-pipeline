"""Follow-up questions on a report: "only Fully Insured", "split it by month", "top 5 only".

A follow-up is sent to /ask as a new question with history (task assigner section 4.4: up to 10 turns):
- the question: the thread so far, "<first question> Follow-up: <f1> Follow-up: <f2>". The engine picks the
  views it shows the model from the question's words, so a bare "split it by month" would get the wrong views;
  on the local 1.5B model bare follow-ups were refused or sent back as questions, combined ones answered.
- the history: the previous question and its SQL, in the model's own reply format, so it edits that query.

Every follow-up is a fresh, fully checked answer: new SQL, the guard again, its own audit line, and a layout
chosen again from the new result's shape. Nothing here talks to the API; views.py does.
"""
from __future__ import annotations

import json

from nsh_pipeline.api.presentation import column_kinds

MAX_FOLLOWUPS = 4       # follow-ups in one thread, so the combined question stays short
MAX_QUESTION = 1000     # AskRequest.question
MAX_TURN = 2000         # Turn.content
TITLE_MAX = 120


def thread_of(answer: dict) -> list[str]:
    """The questions the user typed to get here: the first question, then each follow-up."""
    return list(answer.get("_thread") or [answer.get("question") or ""])


def can_follow_up(answer: dict | None) -> bool:
    return bool(answer and answer.get("status") == "ok" and answer.get("sql")
                and len(thread_of(answer)) <= MAX_FOLLOWUPS)


def question_for(thread: list[str]) -> str:
    """What is sent as the question: the first question with every follow-up after it."""
    first, *more = [t.strip() for t in thread]
    return (first + "".join(f" Follow-up: {f}" for f in more))[:MAX_QUESTION]


def history_for(answer: dict) -> list[dict]:
    """The previous exchange as the model's own reply format ({"action": "sql", "views", "sql"}). Empty when it
    would not fit the API's turn limit: the combined question still carries the thread."""
    reply = json.dumps({"action": "sql", "views": list(answer.get("views") or []), "sql": answer.get("sql") or ""},
                       ensure_ascii=False)
    question = answer.get("question") or ""
    if not answer.get("sql") or len(reply) > MAX_TURN or len(question) > MAX_TURN:
        return []
    return [{"role": "user", "content": question}, {"role": "assistant", "content": reply}]


def title_for(parent_title: str, followup: str) -> str:
    """The follow-up report's title: the parent's title and the follow-up, e.g. "MLR by client type · Only 2025"."""
    text = f"{parent_title} · {followup.strip()[:1].upper()}{followup.strip()[1:]}"
    return text if len(text) <= TITLE_MAX else text[: TITLE_MAX - 1] + "…"


def request_for(answer: dict, followup: str, parent_title: str) -> dict:
    """The pending ask for a follow-up on `answer`: {question, history, name, thread, parent}."""
    thread = [*thread_of(answer), followup.strip()]
    return {"question": question_for(thread), "history": history_for(answer),
            "name": title_for(parent_title, followup), "thread": thread, "parent": answer.get("request_id")}


def suggestions(answer: dict, limit: int = 3) -> list[str]:
    """Follow-ups that fit this result's shape: narrow to its first category, add or narrow the time, top 5."""
    columns, rows = list(answer.get("columns") or []), answer.get("rows") or []
    if answer.get("status") != "ok" or not rows or not columns:
        return []
    kinds = column_kinds(columns, rows)
    cats = [c for c in columns if kinds[c] == "category"]
    times = [c for c in columns if kinds[c] == "time"]
    nums = [c for c in columns if kinds[c] == "number"]
    out = []
    if cats and len({str(r[columns.index(cats[0])]) for r in rows}) > 1:
        out.append(f"Only {rows[0][columns.index(cats[0])]}")
    if not times and nums:
        out.append("Split it by month")
    elif times and answer.get("data_as_of"):
        out.append(f"Only {str(answer['data_as_of'])[:4]}")
    if cats and nums and not times and len(rows) > 5:
        out.append("Top 5 only")
    asked = {t.strip().lower() for t in thread_of(answer)}
    return [s for s in out if s.lower() not in asked][:limit]
