"""The "How it got here" panel: the answer's steps in plain English, oldest first.

Everything here is read from the /ask response: the engine's own step log (`trace`), the plan of the executed
SQL (`plan`, read from the SQL itself), the semantic-layer definitions it used, the guard's checks and the layout
the app chose. Nothing is the model's own account of its reasoning: a small model's "explanation" can disagree
with the SQL it wrote, while these steps are what actually happened.

Engines that do not log steps (the golden stand-in) still get the plan, checks, layout and confidence chapters.
"""
from __future__ import annotations

from nsh_pipeline.api.presentation import column_kinds
from nsh_pipeline.ui import theme
from nsh_pipeline.ui.compose import label

MAX_TERMS = 5
ACTIONS = {"sql": "wrote a query", "clarify": "decided to ask you a question first",
           "refuse": "decided the question should not be answered"}
WHY = {
    "kpi tiles": "headline numbers as tiles",
    "trend line": "a date column, so the values are drawn over time",
    "ranked bar": "one value per category, ranked so the largest is first",
    "diverging bar": "a rate (it doesn't add up across categories), so each category is compared with the mean",
    "donut": "amounts that add up, so each category's share of the total",
    "split bar": "several numbers in the same unit, side by side per category",
    "scatter": "two numbers per category, plotted against each other",
    "grid": "the full result as a table",
}


def ms_text(ms) -> str:
    if not ms or ms < 1:
        return ""
    return f"{ms / 1000:.1f} s" if ms >= 1000 else f"{ms:,.0f} ms"


def _code(text) -> str:
    return theme.code(str(text))


def _join(items, limit: int = 6) -> str:
    items = list(items)
    shown = ", ".join(_code(i) for i in items[:limit])
    return shown + (f" and {len(items) - limit} more" if len(items) > limit else "")


def _steps(answer: dict, name: str) -> list[dict]:
    return [s for s in answer.get("trace") or [] if s.get("step") == name]


def followed(answer: dict) -> dict | None:
    """Chapter 0 of a follow-up: what came before and how it was sent."""
    thread = answer.get("_thread") or []
    if len(thread) < 2:
        return None
    items = [("info", f"Started from “{theme._e(thread[0])}”")]
    items += [("info", f"Then “{theme._e(q)}”") for q in thread[1:-1]]
    items.append(("ok", f"Now “{theme._e(thread[-1])}”: sent together with the earlier question"
                        f"{'s' if len(thread) > 2 else ''} and the previous SQL, so the model edits that query"))
    return {"title": "Followed up on the previous report", "tone": "ok",
            "sub": "A new answer with its own SQL and checks, not a filter on the old numbers", "items": items}


def understood(answer: dict) -> dict | None:
    """Chapter 1: the business terms the question matched, the views offered to the model and the examples."""
    terms = list({(t.get("term"), t.get("maps_to")): t
                  for t in (answer.get("definitions") or {}).get("terms") or []}.values())  # the engine can repeat one
    step = (_steps(answer, "understand") or [{}])[0]
    detail = step.get("detail") or {}
    items = []
    for term in terms[:MAX_TERMS]:
        maps = f" → {_code(term['maps_to'])}" if term.get("maps_to") else ""
        definition = (f' <span class="def">{theme._e(term["definition"])}</span>'
                      if term.get("definition") else "")
        items.append(("ok", f"<b>{theme._e(term['term'])}</b>{maps}{definition}"))
    if len(terms) > MAX_TERMS:
        items.append(("info", f"and {len(terms) - MAX_TERMS} more glossary terms"))
    if detail.get("views"):
        used = set((answer.get("plan") or {}).get("views") or [])
        offered = ", ".join(f"<b>{_code(v)}</b>" if v in used else _code(v) for v in detail["views"])
        items.append(("info", f"Showed the model {len(detail['views'])} governed "
                              f"view{'s' if len(detail['views']) != 1 else ''}: {offered}"
                              + (" (bold = used)" if used else "")))
    if detail.get("examples"):
        n = detail["examples"]
        items.append(("info", f"Gave it {n} similar solved question{'s' if n != 1 else ''} as examples"))
    if not items:
        return None
    sub = (f"Matched {len(terms)} business term{'s' if len(terms) != 1 else ''} from the glossary"
           if terms else "Picked the parts of the data model the question is about")
    return {"title": "Understood the question", "tone": "ok", "sub": theme._e(sub), "items": items}


def wrote(answer: dict) -> dict | None:
    """Chapter 2: each attempt at the SQL, including what the checker sent back and the repair."""
    trace = answer.get("trace") or []
    model = answer.get("model") or "the model"
    if not trace:
        if not answer.get("sql"):
            return None
        source = ("Used the stored SQL of the matching evaluation question (development stand-in, no LLM)"
                  if answer.get("engine") == "golden" else f"{model} wrote the query")
        return {"title": "Wrote the SQL", "tone": "ok", "sub": theme._e(source), "items": []}
    items, total, repaired = [], 0.0, False
    for step in trace:
        name, status, detail = step.get("step"), step.get("status"), step.get("detail") or {}
        if name == "generate":
            total += step.get("ms") or 0
            attempt = detail.get("attempt", 1)
            who = theme._e(detail.get("model") or model)
            if status == "done":
                took = ms_text(step.get("ms"))
                items.append(("ok", f"Attempt {attempt}: {_code(who)} {ACTIONS.get(detail.get('action'), 'replied')}"
                                    + (f" in {took}" if took else "")))
            else:
                items.append(("bad", f"Attempt {attempt}: the reply could not be used — "
                                     f"{theme._e(detail.get('error') or 'unreadable reply')}"))
        elif name == "repair":
            repaired = True
            items.append(("fix", f"Sent it back to be fixed: {theme._e(detail.get('reason') or 'the check failed')}"))
        elif name == "validate" and status == "block":
            items.append(("bad", "The checker blocked it: "
                                 + theme._e("; ".join(detail.get("reasons") or []) or "a rule failed")))
        elif name == "execute" and status == "failed":
            items.append(("bad", f"It failed on the warehouse: {theme._e(detail.get('error') or 'error')}"))
    if not items:
        return None
    attempts = max([s.get("detail", {}).get("attempt", 1) for s in trace if s.get("step") == "generate"] or [1])
    if repaired:
        sub = f"Needed {attempts} attempts: an earlier one was checked, rejected and repaired"
    else:
        sub = "Right first time" if answer.get("status") == "ok" else f"{attempts} attempt{'s' if attempts > 1 else ''}"
    return {"title": "Wrote the SQL", "tone": "fix" if repaired else "ok", "ms": total, "sub": theme._e(sub),
            "items": items}


def planned(answer: dict) -> dict | None:
    """Chapter 3: what the final query computes, read from the SQL (measure, split, filters, period, sort)."""
    plan = answer.get("plan") or {}
    if not plan or answer.get("status") not in ("ok", "failed"):
        return None
    definitions = answer.get("definitions") or {}
    metrics = {m["name"]: m for m in definitions.get("metrics") or []}
    views = {v["name"]: v for v in definitions.get("views") or []}
    items = []
    for name in plan.get("metrics") or []:
        metric = metrics.get(name)
        what = (f"{theme._e(metric.get('label') or label(name))} — "
                f'<span class="def">{theme._e(metric.get("description") or "")}</span>'
                if metric else theme._e(label(name)))
        items.append(("ok", f"Measure {_code(name)}: {what}"))
    if plan.get("dimensions"):
        items.append(("ok", f"Split by {_join(plan['dimensions'])}"))
    for name in plan.get("views") or []:
        grain = (views.get(name) or {}).get("grain")
        grain_html = f' <span class="def">({theme._e(grain)})</span>' if grain else ""
        items.append(("ok", f"From {_code(name)}{grain_html}"))
    if plan.get("filters"):
        items.append(("ok", f"Only rows where {_join(plan['filters'], 4)}"))
    period = plan.get("time_range")
    if period:
        start, end = period.get("start") or "the first date", period.get("end") or "the latest date"
        items.append(("ok", f"Period: {theme._e(start)} to {theme._e(end)} on {_code(period.get('column'))}"))
    else:
        items.append(("info", "Period: every date in the data (no date filter)"))
    if plan.get("order_by"):
        items.append(("ok", f"Sorted by {_join(plan['order_by'], 2)}"))
    if plan.get("limit"):
        items.append(("ok", f"Kept the top {plan['limit']:,} rows"))
    return {"title": "Planned the calculation", "tone": "ok",
            "sub": "Read back from the final SQL, so it is what actually ran", "items": items}


def checked(answer: dict) -> dict | None:
    """Chapter 4: the guard's checks on the final query (and the rewrites it made, e.g. the tenant filter)."""
    checks = answer.get("checks") or []
    if not checks:
        return None
    # the passed checks on one line; what changed the query or needs a look (rewrites, warnings, blocks) spelled out
    mark = {"applied": "fix", "warning": "warn", "blocked": "bad"}
    passed = [c for c in checks if c["status"] == "passed"]
    items = [("ok", "Passed: " + " · ".join(theme._e(c["label"]) for c in passed))] if passed else []
    items += [(mark[c["status"]], f"<b>{theme._e(c['label'])}</b>"
               + (f' <span class="def">{theme._e(c["detail"])}</span>' if c.get("detail") else ""))
              for c in checks if c["status"] in mark]
    blocked = any(c["status"] == "blocked" for c in checks)
    applied = any(c["status"] == "applied" and c["rule_id"] == "GUARD-TENANT-001" for c in checks)
    sub = ("Blocked by a safety rule" if blocked else
           f"Passed {len(checks)} safety checks" + (" and added your client filter" if applied else ""))
    return {"title": "Checked it before running", "tone": "fail" if blocked else "ok", "sub": theme._e(sub),
            "items": items}


def ran(answer: dict) -> dict | None:
    """Chapter 5: running the checked query on the warehouse."""
    if answer.get("status") != "ok":
        return None
    executes = [s for s in _steps(answer, "execute") if s.get("status") == "done"]
    ms = executes[-1].get("ms") if executes else None
    rows = int(answer.get("row_count") or 0)
    items = []
    if answer.get("suppressed_rows"):
        items.append(("warn", f"Hid {answer['suppressed_rows']:,} small group(s) to protect privacy"))
    if answer.get("truncated"):
        items.append(("warn", f"Kept the first {len(answer.get('rows') or []):,} of {rows:,} rows"))
    items += [("warn", theme._e(note)) for note in answer.get("notes") or []]
    return {"title": "Ran it on the warehouse", "tone": "ok", "ms": ms,
            "sub": theme._e(f"{rows:,} row{'s' if rows != 1 else ''} back"
                            + (f" from {answer['data_version']}" if answer.get("data_version") else "")
                            + (f" (data as of {answer['data_as_of']})" if answer.get("data_as_of") else "")),
            "items": items}


def showed(answer: dict, composed: dict | None) -> dict | None:
    """Chapter 6: the layout, chosen by fixed rules from the shape of the result (never by the model)."""
    if answer.get("status") != "ok" or not answer.get("rows"):
        return None
    columns, rows = list(answer.get("columns") or []), answer.get("rows") or []
    kinds = column_kinds(columns, rows)
    shape = " + ".join(f"{label(c)} ({kinds[c]})" for c in columns[:5]) + (" …" if len(columns) > 5 else "")
    blocks = [b for b in (composed or {}).get("blocks") or [] if b.split(" (")[0] in WHY]
    items = [("ok", f"<b>{theme._e(b)}</b>: {theme._e(_why(b))}") for b in blocks]
    return {"title": "Chose how to show it", "tone": "ok",
            "sub": theme._e(f"Result shape: {len(rows):,} row{'s' if len(rows) != 1 else ''} × {shape}"),
            "items": items}


def _why(block: str) -> str:
    if block.startswith("trend line (by "):
        split = block[len("trend line (by "):-1]
        return f"a date and a {split} column, so one line per {split} over time"
    return WHY[block.split(" (")[0]]


def stopped(answer: dict) -> dict | None:
    """The last chapter of an answer that did not finish: the question back, the refusal or the error."""
    status = answer.get("status")
    if status == "clarify":
        return {"title": "Asked you to clarify", "tone": "stop",
                "sub": theme._e(answer.get("clarification") or "It needs one more detail."), "items": []}
    if status == "refused":
        return {"title": "Refused", "tone": "fail", "sub": "",
                "items": [("bad", theme._e(r)) for r in answer.get("reasons") or ["The request was refused."]]}
    if status == "failed":
        return {"title": "Could not answer", "tone": "fail", "sub": theme._e(answer.get("error") or "Unknown error."),
                "items": []}
    return None


def sure(answer: dict) -> dict | None:
    """Chapter 7: the confidence rule's level and its reasons (a fixed rule on the checks, decision 147)."""
    level = answer.get("confidence")
    if answer.get("status") != "ok" or not level:
        return None
    reasons = answer.get("confidence_reasons") or []
    return {"title": f"Confidence: {level.capitalize()}", "tone": {"high": "ok", "medium": "fix"}.get(level, "fail"),
            "sub": "A fixed rule on the checks above, not a guess by the model",
            "items": [("info", theme._e(r)) for r in reasons]}


def chapters(answer: dict, composed: dict | None = None) -> list[dict]:
    """The panel's chapters for one answer, oldest first; empty when there is nothing to tell."""
    out = [followed(answer), understood(answer), wrote(answer), planned(answer)]
    if answer.get("status") == "ok":
        out += [checked(answer), ran(answer), showed(answer, composed), sure(answer)]
    else:
        out += [checked(answer) if answer.get("status") == "refused" else None, stopped(answer)]
    return [c for c in out if c]


def story_html(answer: dict, composed: dict | None = None) -> str:
    found = chapters(answer, composed)
    return theme.story(found) if found else ""
