"""What the app shows around an answer: views read, measure formulas, guard checks, pipeline steps, confidence.

Everything here is read from the SQL and from the guard's result (Raj's ``nsh_pipeline.guard``), never from
the LLM. The app's "Trust & governance" panel and its pipeline strip (the NSH design concept) draw these
fields; docs/api.md describes them.

    views        governed views the SQL reads (sqlglot)
    measures     each computed output column and the SQL expression behind it, with the semantic layer's label
    checks       one pill per guard check: passed, applied (a rewrite such as the tenant filter), warning, blocked
    steps        Understand -> Plan -> Generate SQL -> Validate -> Execute -> Visualize -> Narrate, with status
    confidence   high | medium | low, by a fixed rule on the checks (decision 147), not a model probability
"""
from __future__ import annotations

import re
from typing import Any

PIPELINE = ("Understand", "Plan", "Generate SQL", "Validate", "Execute", "Visualize", "Narrate")
GUARD_SOURCE = "nsh_pipeline.guard"

# Short pill labels for Raj's rule ids (the full summary goes in `detail`, from guard.rules.RULES).
RESULT_WARNINGS = {
    "RESULT-CELL-001": "small cells suppressed",
    "RESULT-ROWS-001": "row count unusual",
    "RESULT-MONEY-001": "money units look off",
    "RESULT-KEY-001": "null join key",
    "RESULT-CTRL-001": "does not reconcile",
    "RESULT-HAZARD-001": "data hazard noted",
    "RESULT-LIMIT-001": "rows capped",
}


def _rule_summary(rule_id: str) -> str | None:
    try:
        from nsh_pipeline.guard.rules import RULES
    except ImportError:  # pragma: no cover - the guard ships in this package
        return None
    rule = RULES.get(rule_id)
    return rule.summary if rule else None


def _parse(sql: str | None):
    if not sql:
        return None
    try:
        import sqlglot
        return sqlglot.parse_one(sql, read="duckdb")
    except Exception:  # noqa: BLE001 - provenance is best effort; the guard already parsed what ran
        return None


def sql_views(sql: str | None, governed: set[str] | None = None) -> list[str]:
    """Governed views the SQL reads, in order of first use (all tables when ``governed`` is None)."""
    from sqlglot import exp

    tree = _parse(sql)
    if tree is None:
        return []
    ctes = {cte.alias_or_name for cte in tree.find_all(exp.CTE)}
    names = {table.name for table in tree.find_all(exp.Table)
             if table.name and table.name not in ctes and (governed is None or table.name in governed)}
    text = sql.lower()

    def position(name: str) -> int:
        match = re.search(rf"\b{re.escape(name.lower())}\b", text)
        return match.start() if match else len(text)

    return sorted(names, key=lambda name: (position(name), name))


def sql_measures(sql: str | None, columns: list[str], metrics: dict | None = None) -> list[dict]:
    """Computed output columns -> {column, expression, label, unit}. A bare column passed through is skipped."""
    from sqlglot import exp

    tree = _parse(sql)
    if tree is None:
        return []
    defined: dict[str, Any] = {}
    for select in tree.find_all(exp.Select):
        for projection in select.expressions:
            if isinstance(projection, exp.Alias):
                defined.setdefault(projection.alias, projection.this)
    metrics = metrics or {}
    out = []
    for name in columns:
        expression = defined.get(name)
        if isinstance(expression, exp.Column) and expression.name in defined and expression.name != name:
            expression = defined[expression.name]
        if expression is None or isinstance(expression, exp.Column):
            continue
        metric = metrics.get(name)
        get = metric.get if isinstance(metric, dict) else (lambda key, m=metric: getattr(m, key, None))
        out.append({"column": name, "expression": expression.sql(dialect="duckdb"),
                    "label": get("label"), "unit": get("unit")})
    return out


def _check(rule_id: str, label: str, status: str) -> dict:
    return {"rule_id": rule_id, "label": label, "status": status, "detail": _rule_summary(rule_id)}


def checks_from_guard(guard: dict | None, role: str, status: str) -> list[dict]:
    """The guard's result as pills. Raj's guard gives one pill per rule family; the engine's built-in check one."""
    if not guard:
        return []
    if guard.get("source") != GUARD_SOURCE:
        passed = guard.get("passed", guard.get("verdict") == "pass")
        return [{"rule_id": "BUILTIN", "label": "read-only · governed views · no PHI (built-in check)",
                 "status": "passed" if passed else "blocked", "detail": "; ".join(guard.get("reasons") or [])
                 or None}]
    ids = list(guard.get("rule_ids") or [])
    if guard.get("verdict") == "block":
        return [{"rule_id": rid, "label": "blocked: " + rid, "status": "blocked", "detail": _rule_summary(rid)}
                for rid in ids] or [{"rule_id": "GUARD", "label": "blocked by the validator", "status": "blocked",
                                     "detail": "; ".join(guard.get("reasons") or []) or None}]
    out = [_check("GUARD-STMT-001", "read-only SELECT", "passed"),
           _check("GUARD-SRC-001", "governed views only", "passed"),
           _check("GUARD-COL-002", "named columns · no SELECT *", "passed"),
           _check("GUARD-PHI-001", "no PHI in output", "blocked" if "RESULT-PHI-001" in ids else "passed")]
    if role == "internal":
        out.append(_check("GUARD-TENANT-001", "all clients · internal role", "passed"))
    else:
        out.append(_check("GUARD-TENANT-001", "tenant filter injected",
                          "applied" if "GUARD-TENANT-001" in ids else "passed"))
    if "GUARD-ORG-001" in ids:
        out.append(_check("GUARD-ORG-001", "excluded orgs filtered", "applied"))
    out.append(_check("GUARD-LIMIT-001", "row cap", "applied" if "GUARD-LIMIT-001" in ids else "passed"))
    if status != "ok":
        return out
    for rule_id, label in RESULT_WARNINGS.items():
        if rule_id in ids:
            out.append(_check(rule_id, label, "warning"))
    for rule_id, label in (("RESULT-MONEY-001", "money units checked"), ("RESULT-ROWS-001", "row count sane"),
                           ("RESULT-CELL-001", "small cells checked")):
        if rule_id not in ids:
            out.append(_check(rule_id, label, "passed"))
    return out


def pipeline_steps(fields: dict, checks: list[dict]) -> list[dict]:
    """The seven steps with status done | stopped (needs the user) | failed | skipped, and ms where known."""
    latency = ((fields.get("intent") or {}).get("latency_ms") or {}) if isinstance(fields.get("intent"), dict) \
        else {}
    ms = {"Generate SQL": latency.get("llm"), "Validate": latency.get("validate"), "Execute": latency.get("execute")}
    status = fields["status"]
    blocked = any(c["status"] == "blocked" for c in checks)
    if status == "ok":
        last, outcome = len(PIPELINE), "done"
    elif status == "clarify":
        last, outcome = (PIPELINE.index("Validate") if fields.get("sql_generated") else PIPELINE.index("Plan")), \
            "stopped"
    elif status == "refused":
        last, outcome = (PIPELINE.index("Validate") if blocked or fields.get("sql_generated")
                         else PIPELINE.index("Plan")), "failed"
    else:
        if fields.get("sql_executed"):
            last = PIPELINE.index("Execute")
        elif fields.get("sql_generated"):
            last = PIPELINE.index("Validate")
        else:
            last = PIPELINE.index("Generate SQL")
        outcome = "failed"
    steps = []
    for i, name in enumerate(PIPELINE):
        if status == "ok" or i < last:
            state = "done"
        elif i == last:
            state = outcome
        else:
            state = "skipped"
        steps.append({"name": name, "status": state, "ms": ms.get(name) if state == "done" else None})
    return steps


def confidence(fields: dict, checks: list[dict], suppressed_rows: int) -> tuple[str | None, list[str]]:
    """A fixed rule on the checks (decision 147): not a probability that the answer is right."""
    if fields["status"] != "ok":
        return None, []
    reasons = []
    warnings = [c["label"] for c in checks if c["status"] == "warning"]
    if not checks:
        reasons.append("no SQL validator ran on this answer")
    if (fields.get("attempts") or 0) > 1:
        reasons.append("the SQL needed a repair")
    if suppressed_rows:
        reasons.append(f"{suppressed_rows} small-cell row{'s' if suppressed_rows != 1 else ''} hidden")
    if fields.get("truncated"):
        reasons.append("more rows than the row cap")
    reasons += [w for w in warnings if w not in ("small cells suppressed", "rows capped")]
    if reasons:
        return "medium", reasons
    return "high", ["every check passed on the first attempt"]


PLAN_KEYS = ("views", "metrics", "dimensions", "filters", "time_range", "order_by", "limit")


def answer_plan(intent: dict | None, sql: str | None, layer=None) -> dict | None:
    """The plan of the SQL: the engine's own (Kalpan's intent carries extract_plan's keys) or, for an engine
    that does not report one (the golden stand-in), read from the SQL with the semantic layer."""
    intent = intent or {}
    if "metrics" in intent and "dimensions" in intent:
        return {key: intent[key] for key in PLAN_KEYS if intent.get(key) is not None}
    if not sql or layer is None:
        return None
    try:
        from nsh_pipeline.nl2sql.plan import extract_plan
        return extract_plan(sql, layer)
    except Exception:  # noqa: BLE001 - no plan is shown rather than a failed answer
        return None


def answer_definitions(definitions: dict | None, plan: dict | None, question: str, layer=None) -> dict:
    """The semantic-layer metrics, views and glossary terms behind the answer: the engine's, else looked up
    from the plan and the question (same function as the engine's)."""
    if definitions and any(definitions.get(key) for key in ("metrics", "views", "terms")):
        return {key: list(definitions.get(key) or []) for key in ("metrics", "views", "terms")}
    if layer is None:
        return {}
    try:
        from nsh_pipeline.nl2sql.engine import definitions as lookup
        return lookup(plan, question, layer)
    except Exception:  # noqa: BLE001 - no definitions are shown rather than a failed answer
        return {}
