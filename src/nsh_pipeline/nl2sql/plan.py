"""The query plan behind a SQL answer, in the golden_plan format Raj's plan-accuracy metric reads:
views, metrics, dimensions, filters, time_range, order_by, limit (evals/plan.py, decision 121).

Read from the SQL itself (sqlglot), so it always describes what actually ran:
    views       governed views the query reads (CTE names excluded)
    metrics     output columns named like a semantic-layer metric
    dimensions  GROUP BY columns
    filters     WHERE and aggregate FILTER (WHERE ...) conditions, except those on the view's time column
    time_range  conditions on the time column: >= / > / = / BETWEEN give the start; <= gives the end and
                < gives the day before (golden plans use inclusive ends); month = DATE gives the whole month
    order_by    "column asc|desc"; limit the LIMIT value
"""
from __future__ import annotations

import calendar
from datetime import date, timedelta

import sqlglot
from sqlglot import exp

from nsh_pipeline.semantic.layer import SemanticLayer


def _date(node) -> date | None:
    text = node.this if isinstance(node, exp.Literal) else None
    if isinstance(node, (exp.Cast, exp.TryCast)) or (isinstance(node, exp.Anonymous) is False and
                                                      node.__class__.__name__ in ("Date", "DateStrToDate")):
        inner = node.this if hasattr(node, "this") else None
        text = inner.this if isinstance(inner, exp.Literal) else text
    try:
        return date.fromisoformat(str(text)[:10]) if text else None
    except ValueError:
        return None


def _conjuncts(node) -> list:
    if node is None:
        return []
    if isinstance(node, exp.And):
        return _conjuncts(node.left) + _conjuncts(node.right)
    if isinstance(node, exp.Paren):
        return _conjuncts(node.this)
    return [node]


def _time(cond, time_columns: set[str], bounds: dict) -> bool:
    """Record a time-column bound; True when ``cond`` was a time condition."""
    if isinstance(cond, exp.Between) and isinstance(cond.this, exp.Column) and cond.this.name in time_columns:
        bounds.update(column=cond.this.name, start=_date(cond.args.get("low")), end=_date(cond.args.get("high")))
        return True
    if not isinstance(cond, (exp.GTE, exp.GT, exp.LT, exp.LTE, exp.EQ)):
        return False
    left, right = cond.left, cond.right
    if not (isinstance(left, exp.Column) and left.name in time_columns):
        return False
    value = _date(right)
    if value is None:
        return False
    bounds["column"] = left.name
    if isinstance(cond, (exp.GTE, exp.GT)):
        bounds["start"] = value
    elif isinstance(cond, exp.LTE):
        bounds["end"] = value
    elif isinstance(cond, exp.LT):
        bounds["end"] = value - timedelta(days=1)
    else:   # equality: a whole month for month columns, else one day; several equalities widen the range
        last = calendar.monthrange(value.year, value.month)[1]
        end = value.replace(day=last) if "month" in left.name else value
        bounds["start"] = min(bounds.get("start") or value, value)
        bounds["end"] = max(bounds.get("end") or end, end)
    return True


def _unqualified(node) -> str:
    """SQL of a condition without table aliases (s.is_debit_card -> is_debit_card)."""
    node = node.copy()
    for column in node.find_all(exp.Column):
        column.set("table", None)
    return node.sql(dialect="duckdb")


def _output_name(node, outputs: list, select) -> str | None:
    """A GROUP BY / ORDER BY item as an output name: a column, an ordinal (GROUP BY 1) or a repeated expression."""
    if isinstance(node, exp.Literal) and node.is_int and 0 < int(node.this) <= len(outputs):
        return outputs[int(node.this) - 1]
    if isinstance(node, exp.Column):
        return node.name
    for expression in select.expressions:
        inner = expression.this if isinstance(expression, exp.Alias) else expression
        if inner == node:
            return expression.alias_or_name
    return None


def extract_plan(sql: str, layer: SemanticLayer) -> dict | None:
    try:
        tree = sqlglot.parse_one(sql, read="duckdb")
    except sqlglot.errors.ParseError:
        return None
    if tree is None or tree.find(exp.Select) is None:
        return None
    ctes = {cte.alias_or_name for cte in tree.find_all(exp.CTE)}
    views = sorted({t.name for t in tree.find_all(exp.Table) if t.name in layer.view_map and t.name not in ctes})
    metric_names = {m.name for v in views for m in layer.view(v).metrics}
    time_columns = {layer.view(v).time_column for v in views if layer.view(v).time_column}
    select = tree if isinstance(tree, exp.Select) else tree.find(exp.Select)
    outputs = [e.alias_or_name for e in (select.expressions if select else [])]
    conditions = _conjuncts(select.args.get("where").this) if select and select.args.get("where") else []
    for agg_filter in tree.find_all(exp.Filter):
        where = agg_filter.args.get("expression")
        conditions += _conjuncts(where.this if isinstance(where, exp.Where) else where)
    bounds: dict = {}
    filters = [_unqualified(c) for c in conditions if not _time(c, time_columns, bounds)]
    group = select.args.get("group") if select else None
    order = select.args.get("order") if select else None
    limit = select.args.get("limit") if select else None
    plan = {
        "views": views,
        # a metric: an output named like a semantic-layer metric, or any aggregated output
        "metrics": [e.alias_or_name for e in (select.expressions if select else [])
                    if e.alias_or_name in metric_names or e.find(exp.AggFunc) is not None],
        "dimensions": [n for n in (_output_name(g, outputs, select) for g in (group.expressions if group else []))
                       if n],
        "filters": list(dict.fromkeys(filters)),
        "time_range": None if not bounds else {"column": bounds["column"],
                                               "start": bounds.get("start") and bounds["start"].isoformat(),
                                               "end": bounds.get("end") and bounds["end"].isoformat()},
        # the primary sort only: tie-breakers (ORDER BY metric DESC, client) are not part of the plan
        "order_by": [f"{_output_name(o.this, outputs, select) or o.this.sql(dialect='duckdb')} "
                     f"{'desc' if o.args.get('desc') else 'asc'}" for o in (order.expressions if order else [])][:1],
    }
    if limit is not None and isinstance(limit.expression, exp.Literal):
        plan["limit"] = int(limit.expression.this)
    return plan
