"""Execution accuracy: a model answers golden questions through the real engine on the warehouse, and its
result is compared with the golden result (golden tolerance; column names and order do not matter, row order
only when the question says so). Raj's eval runner reports the same metric for the CI gate; this module is
what tuning, selection and retraining call directly.
"""
from __future__ import annotations

import math
import statistics
from collections import defaultdict

from nsh_pipeline.nl2sql.contracts import UserContext
from nsh_pipeline.nl2sql.engine import NL2SQLEngine


def _norm(value):
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return None if isinstance(value, float) and math.isnan(value) else float(value)
    return str(value)


def _row_key(row: list) -> tuple:
    values = [_norm(v) for v in row]
    numbers = sorted(v for v in values if isinstance(v, float))
    others = sorted(str(v) for v in values if not isinstance(v, float))
    return tuple(numbers), tuple(others)


def _close(a: float, b: float, tolerance: dict) -> bool:
    return math.isclose(a, b, rel_tol=max(float(tolerance.get("rel") or 0), 1e-9),
                        abs_tol=max(float(tolerance.get("abs") or 0), 1e-6))


def results_match(expected: dict, columns: list, rows: list, tolerance: dict | None = None) -> bool:
    tolerance = tolerance or {}
    exp_rows = expected.get("rows") or []
    if len(exp_rows) != len(rows) or (exp_rows and len(exp_rows[0]) != len(rows[0])):
        return False
    exp_keys, act_keys = [_row_key(r) for r in exp_rows], [_row_key(r) for r in rows]
    if not tolerance.get("order_matters"):
        exp_keys, act_keys = sorted(exp_keys, key=repr), sorted(act_keys, key=repr)
    for (en, eo), (an, ao) in zip(exp_keys, act_keys):
        if eo != ao or len(en) != len(an) or not all(_close(a, b, tolerance) for a, b in zip(en, an)):
            return False
    return True


def evaluate_engine(engine: NL2SQLEngine, questions: list[dict], limit: int | None = None) -> dict:
    """Execution accuracy and latency over golden questions (internal user, no history)."""
    user = UserContext(user_id="eval", role="internal")
    rows, latencies, by = [], [], defaultdict(lambda: [0, 0])
    for q in questions[:limit] if limit else questions:
        answer = engine.ask(q["question"], user)
        correct = answer.status == "ok" and results_match(q["expected"], answer.columns, answer.rows, q["tolerance"])
        latencies.append(answer.latency_ms)
        for key in (f"domain:{q['domain']}", f"difficulty:{q['difficulty']}"):
            by[key][0] += int(correct)
            by[key][1] += 1
        rows.append({"id": q["id"], "correct": correct, "status": answer.status, "sql": answer.sql_executed
                     or answer.sql_generated, "error": answer.error, "latency_ms": answer.latency_ms})
    n = len(rows)
    return {
        "questions": n,
        "accuracy": round(sum(r["correct"] for r in rows) / n, 4) if n else 0.0,
        "valid_sql_rate": round(sum(r["status"] == "ok" for r in rows) / n, 4) if n else 0.0,
        "llm_errors": sum(bool(r["error"]) and r["error"].startswith("LLM error") for r in rows),
        "latency_p50_ms": round(statistics.median(latencies), 1) if latencies else None,
        "latency_p95_ms": round(sorted(latencies)[max(0, math.ceil(0.95 * n) - 1)], 1) if latencies else None,
        "by": {k: round(c / t, 4) for k, (c, t) in sorted(by.items())},
        "failures": [r for r in rows if not r["correct"]][:25],
    }
