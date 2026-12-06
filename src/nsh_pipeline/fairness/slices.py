"""The slice dimensions of the LLM fairness report, derived from the golden question and the asking user.

    domain     the golden question's domain (cards, eligibility, claims, support, billing, reserves, risk)
    segment    the client segments the question is about: a configured segment column (state, group_size_bucket,
               is_vip) is referenced anywhere in its golden SQL; several are possible, none -> "none"
    role       the role of the user the answer was asked as (internal, broker, client)
    phrasing   "short" when the question has at most max_short_words whitespace-separated words, else "long"

Segment and phrasing are not in the eval records, so they come from evals/questions.jsonl (built from
evals/golden_source.yaml). The segment columns must exist in the semantic layer, so a renamed column fails
loudly instead of silently emptying the slice. Roles come from params.yaml -> api.users and guard.tenants.
"""
from __future__ import annotations

import sqlglot
from sqlglot import exp

from nsh_pipeline.guard.tenants import ROLES, UserContext

DIMENSIONS = ("domain", "segment", "role", "phrasing")
QUESTION_DIMENSIONS = ("domain", "segment", "phrasing")   # fixed per question; role depends on who asks
NO_SEGMENT = "none"
PHRASINGS = ("short", "long")


def word_count(question: str) -> int:
    return len(str(question).split())


def phrasing_of(question: str, max_short_words: int) -> str:
    """'short' (at most max_short_words words) or 'long'."""
    return "short" if word_count(question) <= int(max_short_words) else "long"


def referenced_columns(sql: str, dialect: str = "duckdb") -> set[str]:
    """Lower-cased names of every column the SQL references (any clause, any table)."""
    tree = sqlglot.parse_one(sql, read=dialect)
    return {column.name.lower() for column in tree.find_all(exp.Column)}


def segments_of(sql: str, segment_columns: dict[str, str], dialect: str = "duckdb") -> list[str]:
    """Segments whose column the golden SQL references, in configuration order; ["none"] when there is none."""
    columns = referenced_columns(sql, dialect)
    found = [segment for segment, column in segment_columns.items() if str(column).lower() in columns]
    return found or [NO_SEGMENT]


def check_segment_columns(segment_columns: dict[str, str], layer) -> None:
    """Every configured segment column must be a column of at least one governed view."""
    if not segment_columns:
        raise ValueError("llm_fairness.segment_columns is empty")
    if NO_SEGMENT in segment_columns:
        raise ValueError(f"llm_fairness.segment_columns: {NO_SEGMENT!r} is reserved for questions about no segment")
    known = {column.name.lower() for view in layer.views() for column in layer.columns(view)}
    missing = {segment: column for segment, column in segment_columns.items() if str(column).lower() not in known}
    if missing:
        raise ValueError(f"llm_fairness.segment_columns not in the semantic layer: {missing}")


def question_slices(question: dict, settings: dict, dialect: str = "duckdb") -> dict[str, list[str]]:
    """{dimension: [slice, ...]} for the question-level dimensions (domain, segment, phrasing)."""
    return {
        "domain": [str(question["domain"])],
        "segment": segments_of(question["golden_sql"], settings["segment_columns"], dialect),
        "phrasing": [phrasing_of(question["question"], settings["phrasing"]["max_short_words"])],
    }


def known_users(params: dict) -> dict[str, UserContext]:
    """Every configured user (guard.tenants, then api.users) as {lower-cased user id: UserContext}."""
    users = {}
    for section in ((params.get("guard") or {}).get("tenants"), (params.get("api") or {}).get("users")):
        for user_id, entry in (section or {}).items():
            entry = entry or {}
            role = entry.get("role")
            if role not in ROLES:
                raise ValueError(f"user {user_id!r} has role {role!r}; expected one of {ROLES}")
            client_ids = tuple(str(c) for c in entry.get("client_ids") or ())
            if role != "internal" and not client_ids:
                raise ValueError(f"{role} user {user_id!r} needs client_ids")
            users[str(user_id).lower()] = UserContext(str(user_id).lower(), role, client_ids)
    return users


def role_of(user_id: str, users: dict[str, UserContext]) -> str:
    try:
        return users[str(user_id).lower()].role
    except KeyError:
        raise ValueError(f"answer asked as {user_id!r}, who is not in api.users or guard.tenants") from None


def label(record: dict, question_labels: dict[str, list[str]], users: dict[str, UserContext]) -> dict:
    """The record with its ``slices`` ({dimension: [slice, ...]}, all four dimensions) and ``role``."""
    role = role_of(record["user"], users)
    return {**record, "role": role, "slices": {**question_labels, "role": [role]}}
