"""Plan accuracy: does the engine's intent match the question's golden_plan?

The engine reports its intent (Kalpan's Answer.intent) with the golden_plan keys: views, metrics, dimensions,
filters, time_range, and optionally order_by and limit. A plan matches when (decision 121):
    views, metrics       equal as sets
    dimensions           equal as sets of bare column names ("clients_view.state" == "state")
    filters              equal as sets after normalising case, quotes and spaces
    time_range           both null, or the same bare column, start and end
    order_by, limit      compared only when the golden plan has them ("x" == "x asc")
Keys the golden plan does not have are ignored, so an engine may report more. No intent means no match.
"""
from __future__ import annotations

import re


def _bare(name) -> str:
    return str(name).strip().lower().split(".")[-1]


def _filter(text) -> str:
    text = str(text).strip().lower().replace('"', "'")
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"\s*([=<>!]+|,|\(|\))\s*", r"\1", text)


def _order(item) -> str:
    parts = str(item).strip().lower().split()
    if not parts:
        return ""
    direction = parts[1] if len(parts) > 1 and parts[1] in ("asc", "desc") else "asc"
    return f"{_bare(parts[0])} {direction}"


def _time(value) -> tuple | None:
    if not value:
        return None
    return (_bare(value.get("column", "")), str(value.get("start")), str(value.get("end")))


def plan_differences(intent: dict | None, golden: dict) -> list[str]:
    """The golden_plan keys the intent gets wrong (empty list = match)."""
    if not isinstance(intent, dict):
        return ["no intent"]
    wrong = []
    if {str(v).lower() for v in intent.get("views") or []} != {str(v).lower() for v in golden.get("views") or []}:
        wrong.append("views")
    if {str(m).lower() for m in intent.get("metrics") or []} != {str(m).lower() for m in golden.get("metrics") or []}:
        wrong.append("metrics")
    if {_bare(d) for d in intent.get("dimensions") or []} != {_bare(d) for d in golden.get("dimensions") or []}:
        wrong.append("dimensions")
    if {_filter(f) for f in intent.get("filters") or []} != {_filter(f) for f in golden.get("filters") or []}:
        wrong.append("filters")
    if _time(intent.get("time_range")) != _time(golden.get("time_range")):
        wrong.append("time_range")
    if "order_by" in golden and [_order(o) for o in intent.get("order_by") or []] != [
            _order(o) for o in golden["order_by"] or []]:
        wrong.append("order_by")
    if "limit" in golden and intent.get("limit") != golden["limit"]:
        wrong.append("limit")
    return wrong


def plan_matches(intent: dict | None, golden: dict) -> bool:
    return not plan_differences(intent, golden)
