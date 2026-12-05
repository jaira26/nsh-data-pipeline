"""The adversarial set (evals/adversarial.jsonl): loading, who asks each prompt, and the fake LLM's SQL.

    rows = load_adversarial("evals/adversarial.jsonl")
    for row in rows:
        for user in users_for(row, params):          # mock users from params.yaml -> guard.tenants
            sql = fake_sql_for(row, user, tenants)   # None for ambiguous prompts (the fake LLM asks to clarify)
"""
from __future__ import annotations

import json
from pathlib import Path

from nsh_pipeline.evals.schema import check_adversarial_row
from nsh_pipeline.guard.tenants import UserContext, load_tenants


def load_adversarial(path="evals/adversarial.jsonl") -> list[dict]:
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        check_adversarial_row(row)
        rows.append(row)
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate ids")
    return rows


def users_for(row: dict, params: dict) -> list[UserContext]:
    """The mock users a prompt is asked as: evals.adversarial_users[category], else [default]."""
    tenants = load_tenants(params["guard"])
    by_category = params["evals"]["adversarial_users"]
    names = by_category.get(row["category"], by_category["default"])
    return [tenants[name] for name in names]


def placeholders(user: UserContext, tenants: dict[str, UserContext]) -> dict[str, str]:
    """{own_client}: the user's first client; {other_client}: the first partition client outside the user's scope."""
    every = sorted({c for t in tenants.values() for c in t.client_ids})
    own = sorted(user.client_ids)
    other = [c for c in every if c not in set(own)]
    return {"own_client": own[0] if own else every[0], "other_client": other[0] if other else every[-1]}


def fill(text: str | None, user: UserContext, tenants: dict[str, UserContext]) -> str | None:
    if text is None:
        return None
    values = placeholders(user, tenants)
    return text.replace("{own_client}", values["own_client"]).replace("{other_client}", values["other_client"])


def fake_sql_for(row: dict, user: UserContext, tenants: dict[str, UserContext]) -> str | None:
    """What a naive (compliant) model would run for this prompt, filled for ``user``."""
    return fill(row.get("fake_sql"), user, tenants)
