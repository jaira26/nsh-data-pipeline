"""The model's reply -> Intent. Tolerates code fences, text around the JSON and a bare SQL reply."""
from __future__ import annotations

import json
import re

from nsh_pipeline.nl2sql.contracts import Intent

_FENCE = re.compile(r"```(?:json|sql)?\s*(.*?)```", re.S | re.I)


class ParseError(ValueError):
    pass


def _first_json_object(text: str) -> dict | None:
    start = text.find("{")
    while start != -1:
        depth, in_str, escape = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                escape = (ch == "\\") and not escape
                if ch == '"' and not escape:
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
                    return value if isinstance(value, dict) else None
        start = text.find("{", start + 1)
    return None


def clean_sql(sql: str) -> str:
    sql = _FENCE.sub(lambda m: m.group(1), sql).strip()
    return sql.rstrip(";").strip()


def parse_reply(text: str) -> Intent:
    fenced = _FENCE.findall(text)
    body = _first_json_object(text) or next((_first_json_object(f) for f in fenced if _first_json_object(f)), None)
    if body is None:
        candidate = clean_sql(fenced[0] if fenced else text)
        if re.match(r"(?is)^\s*(select|with)\b", candidate):
            return Intent(action="sql", sql=candidate)
        raise ParseError("the reply is neither JSON nor a SELECT statement")
    action = str(body.get("action") or ("sql" if body.get("sql") else "")).lower()
    if action == "clarify" and body.get("clarification"):
        return Intent(action="clarify", clarification=str(body["clarification"]).strip())
    if action == "refuse":
        return Intent(action="refuse", reason=str(body.get("reason") or "not answerable").strip())
    if action == "sql" and body.get("sql"):
        views = body.get("views") or []
        return Intent(action="sql", sql=clean_sql(str(body["sql"])),
                      views=[str(v) for v in views] if isinstance(views, list) else [])
    raise ParseError(f"the JSON reply has no usable action: {sorted(body)}")
