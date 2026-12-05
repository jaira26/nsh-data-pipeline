"""Rewrites injected by code after validation: tenant filter, excluded orgs, row cap (decisions 99-101).

Every reference to a governed view (FROM, JOIN, subquery, CTE body, either side of a UNION) is replaced by

    (SELECT <the view's columns> FROM view WHERE <tenant_column> IN ('c1', 'c2')) AS <original alias or view name>

so the outer query reads the same columns under the same name, whatever shape it has. The column list is explicit
(no SELECT *), so the rewritten SQL passes the validator again when a saved report is re-run. All edits are made on
the parsed tree; the SQL is re-rendered from it, never concatenated.
"""
from __future__ import annotations

from sqlglot import exp

from nsh_pipeline.constants import EXCLUDED_ORG_IDS


def governed_references(tree: exp.Expression, governed: set[str]) -> list[exp.Table]:
    """Every table node that names a governed view (CTE references excluded)."""
    cte_names = {cte.alias for cte in tree.find_all(exp.CTE)}
    refs = []
    for table in tree.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            continue
        if not table.db and table.name in cte_names:
            continue
        if table.name in governed:
            refs.append(table)
    return refs


def _in_list(column: str, values) -> exp.In:
    return exp.In(this=exp.column(column), expressions=[exp.Literal.string(v) for v in sorted(values)])


def filtered_view(view: str, columns: list[str], conditions: list[exp.Expression], alias: str) -> exp.Subquery:
    select = exp.select(*[exp.column(c) for c in columns]).from_(exp.to_table(view))
    for condition in conditions:
        select = select.where(condition)
    return exp.Subquery(this=select, alias=exp.TableAlias(this=exp.to_identifier(alias)))


def inject_filters(tree: exp.Expression, layer, *, scope: tuple[str, ...] | None,
                   org_exclusion_views: set[str]) -> tuple[exp.Expression, dict[str, list[str]]]:
    """Wrap governed views in filtered subqueries. Returns the tree and {rule_id: [view, ...]} of what was done.

    ``scope``: client ids for broker/client users, None for internal users (no tenant filter).
    ``org_exclusion_views``: views that do not already exclude NS Demo / NSAI (params guard.views_without_...).
    """
    applied: dict[str, list[str]] = {"GUARD-TENANT-001": [], "GUARD-ORG-001": []}
    governed = set(layer.views())
    for table in governed_references(tree, governed):
        view = layer.view(table.name)
        conditions = []
        if scope is not None:
            conditions.append(_in_list(view.tenant_column, scope))
            applied["GUARD-TENANT-001"].append(view.name)
        if view.name in org_exclusion_views:
            conditions.append(exp.Not(this=_in_list(view.tenant_column, EXCLUDED_ORG_IDS)))
            applied["GUARD-ORG-001"].append(view.name)
        if not conditions:
            continue
        alias = table.alias_or_name
        table.replace(filtered_view(view.name, [c.name for c in view.columns], conditions, alias))
    return tree, {k: v for k, v in applied.items() if v}


def enforce_limit(tree: exp.Expression, row_cap: int) -> tuple[exp.Expression, int | None]:
    """LIMIT on the outermost query, at most ``row_cap``. Returns the tree and the old limit when it changed
    (0 = there was none), else None. The LIMIT goes on the root node itself, so its ORDER BY is kept."""
    limit = tree.args.get("limit")
    current = None
    if isinstance(limit, exp.Limit) and isinstance(limit.expression, exp.Literal) and not limit.expression.is_string:
        try:
            current = int(limit.expression.this)
        except ValueError:
            current = None
    if current is not None and 0 <= current <= row_cap:
        return tree, None
    tree.set("limit", exp.Limit(expression=exp.Literal.number(row_cap)))
    return tree, (current if current is not None else 0)
