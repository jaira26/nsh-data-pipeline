"""guard.execute: the one way SQL reaches the warehouse (validate -> rewrite -> run read-only -> result checks).

    from nsh_pipeline.guard.execute import execute
    result = execute(sql, user, layer, con)          # con: semantic.warehouse.connect() (read-only)
    result.status                                    # ok | refused | clarify | failed
    result.columns, result.rows                      # empty unless status == ok
    result.findings                                  # result checks (rule id, severity, message)

Order: validator (guard.sql) -> SQL hazards (a domain trap asks for clarification, nothing runs) -> execute
verdict.sql_safe under the execution limits -> PHI and tenant scans (block: result withheld) -> small-cell
suppression -> warnings (row count, money unit, null keys, control totals) -> notes. The engine (Kalpan) and the
saved-report re-run (Het) call this instead of con.execute, so no query reaches the database unvalidated.

Execution limits (params.yaml -> guard), enforced while the query runs, not only by the LIMIT rewrite:
    query_timeout_seconds   a timer interrupts the connection; the answer is failed with RESULT-TIMEOUT-001
    row_cap                 at most row_cap + 1 rows are fetched; extra rows are dropped with RESULT-LIMIT-001
"""
from __future__ import annotations

import threading
from dataclasses import asdict, dataclass, field
from datetime import date

from nsh_pipeline.guard import checks
from nsh_pipeline.guard.sql import Verdict, analyze
from nsh_pipeline.guard.tenants import scope_of

STATUSES = ("ok", "refused", "clarify", "failed")


class QueryTimeout(Exception):
    """The query ran longer than guard.query_timeout_seconds and was interrupted."""


def run_limited(con, sql: str, *, timeout_seconds: float, row_cap: int) -> tuple[dict, bool]:
    """Run one SELECT with a timeout and a fetch cap. Returns (result, truncated).

    The timer calls con.interrupt(); an interrupt that lands after the query finished is harmless (DuckDB only
    interrupts a running statement). Never fetches more than row_cap + 1 rows.
    """
    from nsh_pipeline.semantic.golden import _json_value
    fired = threading.Event()

    def stop():
        fired.set()
        con.interrupt()

    timer = threading.Timer(timeout_seconds, stop)
    timer.start()
    try:
        cursor = con.execute(sql)
        columns = [d[0] for d in cursor.description]
        raw = cursor.fetchmany(row_cap + 1)
    except Exception as err:
        if fired.is_set():
            raise QueryTimeout(f"query stopped after {timeout_seconds:g}s (guard.query_timeout_seconds)") from err
        raise
    finally:
        timer.cancel()
    truncated = len(raw) > row_cap
    rows = [[_json_value(v) for v in row] for row in raw[:row_cap]]
    return {"columns": columns, "rows": rows, "row_count": len(rows)}, truncated


@dataclass
class GuardedResult:
    status: str
    verdict: Verdict
    sql_executed: str | None = None
    columns: list[str] = field(default_factory=list)
    rows: list[list] = field(default_factory=list)
    row_count: int = 0
    findings: list[checks.Finding] = field(default_factory=list)
    suppressed_rows: int = 0
    error: str | None = None

    @property
    def reasons(self) -> list[str]:
        """Readable reasons for a non-ok status (validator reasons, then blocking/clarifying findings)."""
        if not self.verdict.ok:
            return list(self.verdict.reasons)
        return [f.message for f in self.findings if f.severity in ("block", "clarify")] or (
            [self.error] if self.error else [])

    @property
    def notes(self) -> list[str]:
        """Warnings and notes shown next to an ok answer."""
        return [f.message for f in self.findings if f.severity in ("warn", "suppress", "note")]

    @property
    def rule_ids(self) -> list[str]:
        return list(self.verdict.rule_ids) + [f.rule_id for f in self.findings]

    def to_dict(self) -> dict:
        out = asdict(self)
        out.update(reasons=self.reasons, notes=self.notes, rule_ids=self.rule_ids)
        return out


def execute(sql: str, user, layer, con, *, settings: dict | None = None, as_of: date | None = None,
            controls: tuple[checks.ControlTotal, ...] = ()) -> GuardedResult:
    """Validate and run ``sql`` for ``user``; see the module docstring."""
    if settings is None:
        from nsh_pipeline.config import load_params
        from nsh_pipeline.guard.settings import guard_settings
        settings = guard_settings(load_params())
    analysis = analyze(sql, user, layer, settings=settings)
    verdict = analysis.verdict
    if not verdict.ok:
        return GuardedResult(status="refused", verdict=verdict)

    result_settings = settings["result_checks"]
    hazards = checks.sql_hazards(analysis.tree, analysis.outputs, analysis.views, as_of=as_of,
                                 provisional_days=int(result_settings.get("provisional_days") or 0))
    if any(f.severity == "clarify" for f in hazards):
        return GuardedResult(status="clarify", verdict=verdict, findings=hazards)

    row_cap = int(settings["row_cap"])
    timeout = float(settings["query_timeout_seconds"])
    try:
        result, truncated = run_limited(con, verdict.sql_safe, timeout_seconds=timeout, row_cap=row_cap)
    except QueryTimeout as err:
        stopped = checks.Finding("RESULT-TIMEOUT-001", "block", str(err), {"timeout_seconds": timeout})
        return GuardedResult(status="failed", verdict=verdict, sql_executed=verdict.sql_safe,
                             findings=hazards + [stopped], error=str(err))
    except Exception as err:  # noqa: BLE001 - any database error is a failed answer, reported, never raised
        return GuardedResult(status="failed", verdict=verdict, sql_executed=verdict.sql_safe, findings=hazards,
                             error=f"{type(err).__name__}: {str(err).splitlines()[0][:300]}")

    columns, rows = result["columns"], result["rows"]
    if truncated:
        hazards = hazards + [checks.Finding("RESULT-LIMIT-001", "warn", f"Only the first {row_cap} rows are shown "
                                            "(guard.row_cap).", {"row_cap": row_cap})]
    flags = checks.column_flags(columns, analysis.outputs)
    scope = scope_of(user) if getattr(user, "role", None) in settings["tenant_roles"] else None
    phi_names = {c for cols in layer.phi_columns().values() for c in cols}
    tenant_names = {layer.view(v).tenant_column for v in layer.views()}

    blocking = (checks.phi_scan(columns, rows, flags, phi_names)
                + checks.tenant_scan(columns, rows, flags, scope, tenant_names))
    if blocking:
        return GuardedResult(status="refused", verdict=verdict, sql_executed=verdict.sql_safe, columns=columns,
                             findings=hazards + blocking)

    rows, suppressed = checks.suppress_small_cells(columns, rows, flags, int(settings["min_cell_size"]))
    findings = list(hazards) + ([suppressed] if suppressed else [])
    money = result_settings["money_unit"]
    findings += checks.row_count_check(columns, rows, flags, settings.get("max_client_rows"), scope)
    findings += checks.money_check(columns, rows, flags, float(money["max_median_multiple"]), int(money["min_values"]))
    findings += checks.null_key_check(columns, rows, flags, checks.join_keys(layer))
    for control in controls:
        findings += checks.reconcile(columns, rows, control)
    return GuardedResult(status="ok", verdict=verdict, sql_executed=verdict.sql_safe, columns=columns, rows=rows,
                         row_count=len(rows), findings=findings,
                         suppressed_rows=suppressed.details["rows"] if suppressed else 0)
