"""SQL safety before anything runs, and tenant scope while it runs.

check_sql (built in; Raj's nsh_pipeline.guard.validate replaces it when merged, same result shape):
    exactly one statement, and it is a SELECT (WITH allowed)
    every table it reads is a governed view or a CTE: no base.* / meta.* / information_schema, no schema or
        catalog prefix, no table functions (read_csv, read_parquet, ...)
    no PHI column, and no SELECT * over a view that has PHI columns
Parsing uses DuckDB's own parser (json_serialize_sql), so the check sees exactly what DuckDB would run.

scoped_connection: brokers and clients get temporary views with the governed views' names, filtered to their
client_ids, on a fresh read-only connection. Their SQL (unqualified view names only) can therefore only see
their own clients. Internal users read the governed views directly.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import duckdb

from nsh_pipeline.semantic.layer import SemanticLayer

FORBIDDEN_CLASSES = {"TABLE_FUNCTION"}


@dataclass
class GuardResult:
    passed: bool
    reasons: list[str] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)
    source: str = "nl2sql.safety"

    def as_dict(self) -> dict:
        return {"verdict": "pass" if self.passed else "block", "reasons": self.reasons, "tables": self.tables,
                "source": self.source}


def _walk(node, out: list):
    if isinstance(node, dict):
        out.append(node)
        for value in node.values():
            _walk(value, out)
    elif isinstance(node, list):
        for value in node:
            _walk(value, out)
    return out


def _direct_tables(node) -> list[str]:
    """Tables a SELECT reads directly (through joins, not into subqueries, which are checked on their own)."""
    if not isinstance(node, dict):
        return []
    if node.get("type") == "BASE_TABLE":
        return [node.get("table_name", "")]
    if node.get("type") == "JOIN":
        return _direct_tables(node.get("left")) + _direct_tables(node.get("right"))
    return []


def parse_tree(sql: str) -> dict:
    con = duckdb.connect()
    try:
        tree = json.loads(con.execute("SELECT json_serialize_sql($1)", [sql]).fetchone()[0])
    finally:
        con.close()
    if tree.get("error"):
        raise ValueError(tree.get("error_message") or "SQL does not parse")
    return tree


def check_sql(sql: str, layer: SemanticLayer) -> GuardResult:
    if not sql or not sql.strip():
        return GuardResult(False, ["empty SQL"])
    try:
        statements = duckdb.extract_statements(sql)
    except duckdb.Error as exc:
        return GuardResult(False, [f"SQL does not parse: {exc}"])
    if len(statements) != 1:
        return GuardResult(False, [f"exactly one statement is allowed, got {len(statements)}"])
    if statements[0].type != duckdb.StatementType.SELECT:
        return GuardResult(False, [f"only SELECT is allowed, got {statements[0].type.name}"])
    try:
        nodes = _walk(parse_tree(sql), [])
    except ValueError as exc:
        return GuardResult(False, [f"SQL does not parse: {exc}"])

    reasons: list[str] = []
    ctes = {name for node in nodes for name in (node.get("cte_map") or {}).get("map", [])
            for name in ([name["key"]] if isinstance(name, dict) else [])}
    tables = []
    for node in nodes:
        kind = node.get("type") or node.get("class")
        if kind in FORBIDDEN_CLASSES:
            reasons.append("table functions (read_csv, read_parquet, ...) are not allowed")
        if kind == "BASE_TABLE":
            name = node.get("table_name", "")
            schema, catalog = node.get("schema_name", ""), node.get("catalog_name", "")
            if schema or catalog:
                reasons.append(f"schema-qualified table {'.'.join(p for p in (catalog, schema, name) if p)} is not "
                               "allowed: use the governed view name only")
            elif name in ctes:
                continue
            elif name not in layer.view_map:
                reasons.append(f"{name!r} is not a governed view")
            tables.append(name)
    views = [t for t in tables if t in layer.view_map]
    phi = {col for view in views for col in layer.view(view).phi_columns}
    all_phi = {col for view in layer.view_map.values() for col in view.phi_columns}
    for node in nodes:
        if node.get("class") == "COLUMN_REF":
            column = (node.get("column_names") or [""])[-1]
            if column in phi or column in all_phi:
                reasons.append(f"column {column!r} is personal data (PHI) and cannot be queried")
        if node.get("type") == "SELECT_NODE" and any(e.get("class") == "STAR" for e in node.get("select_list") or []):
            if any(layer.view(t).phi_columns for t in _direct_tables(node.get("from_table"))
                   if t in layer.view_map and t not in ctes):
                reasons.append("SELECT * over a view with PHI columns is not allowed: name the columns")
    reasons = list(dict.fromkeys(reasons))
    return GuardResult(not reasons, reasons, sorted(set(tables)))


def guard(sql: str, layer: SemanticLayer, user) -> GuardResult:
    """Raj's validator when it is merged (nsh_pipeline.guard.validate), else check_sql."""
    try:
        from nsh_pipeline.guard import validate  # type: ignore[import-not-found]
    except ImportError:
        return check_sql(sql, layer)
    result = validate(sql, user=user, layer=layer)  # pragma: no cover (not merged yet)
    if isinstance(result, dict):  # pragma: no cover
        return GuardResult(result.get("verdict") == "pass", list(result.get("reasons") or []),
                           list(result.get("tables") or []), "nsh_pipeline.guard")
    return result  # pragma: no cover


def _quote(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def scoped_connection(warehouse_path, layer: SemanticLayer, user) -> duckdb.DuckDBPyConnection:
    """Read-only connection; for brokers and clients, every governed view filtered to their client_ids."""
    path = Path(warehouse_path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `dvc repro build_warehouse` first")
    con = duckdb.connect(str(path), read_only=True)
    if user.role == "internal":
        return con
    if not user.client_ids:
        con.close()
        raise PermissionError(f"a {user.role} user needs client_ids")
    catalog = con.execute("SELECT current_database()").fetchone()[0]
    scope = ", ".join(_quote(c) for c in user.client_ids)
    for name in layer.views():
        tenant = layer.view(name).tenant_column
        con.execute(f'CREATE TEMP VIEW "{name}" AS SELECT * FROM "{catalog}".main."{name}" '
                    f'WHERE "{tenant}" IN ({scope})')
    return con
