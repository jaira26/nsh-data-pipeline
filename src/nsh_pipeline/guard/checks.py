"""Result checks after execution (scoping FR-7) and SQL hazard patterns (scoping section 14, contract A8).

Every check returns Findings with a severity:
    block     the result is withheld (PHI in the output, a client outside the user's scope)
    suppress  rows removed and noted (small cells, decision 98)
    clarify   the question needs a clarification before any SQL runs (a domain trap)
    warn      the result is returned with a visible warning (row count, money unit, null keys, control total)
    note      context for the reader (provisional recent data)

Column flags come from the validator's lineage (guard.lineage.ColInfo), matched to result columns by position.
All thresholds come from params.yaml -> guard (min_cell_size, result_checks).
"""
from __future__ import annotations

import re
import statistics
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta

from sqlglot import exp

from nsh_pipeline.guard.lineage import NONE, ColInfo

SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[a-z]{2,}\b", re.IGNORECASE)
PHONE = re.compile(r"(?<![\d-])\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?![\d-])")
PHI_NAME = re.compile(r"(^|_)(ssn|dob|birth\w*|first_name|last_name|full_name|email|phone|address|nswid)($|_)",
                      re.IGNORECASE)
CLIENT_COUNT_NAME = re.compile(r"(client_count|active_clients?|number_of_clients|clients)$", re.IGNORECASE)
# A money output named like an amount someone owes or has paid back. No governed column holds either: the swipe
# amount is the full charge and denied_usd the denied part, so "owed" via those fields overstates (contract A8).
OWED_NAME = re.compile(r"owe|overpa|refund|recoup|recover|collected|cash|amount_due|balance_due", re.IGNORECASE)
PMPM_NAME = re.compile(r"pmpm|per_member", re.IGNORECASE)
FULL_AMOUNT_VIEWS = {"swipes_view", "claims_view"}


@dataclass
class Finding:
    rule_id: str
    severity: str
    message: str
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ControlTotal:
    """A known total a result column must reconcile to (FR-7 rule 4), e.g. a saved monthly baseline."""
    column: str
    expected: float
    rel_tol: float = 0.015
    label: str = "control total"


def column_flags(columns: list[str], outputs: list[tuple[str, ColInfo]]) -> list[ColInfo]:
    """Lineage flags per result column (by position; by name if the counts differ)."""
    if len(outputs) == len(columns):
        return [info for _, info in outputs]
    by_name = dict(outputs)
    return [by_name.get(c, NONE) for c in columns]


def _numbers(rows, index) -> list[float]:
    out = []
    for row in rows:
        value = row[index]
        if isinstance(value, bool) or value is None:
            continue
        if isinstance(value, (int, float)):
            out.append(float(value))
    return out


# ---- block ------------------------------------------------------------------------------------------------------
def phi_scan(columns, rows, flags, phi_names: set[str]) -> list[Finding]:
    findings = []
    for i, name in enumerate(columns):
        if flags[i].phi or name in phi_names or PHI_NAME.search(name):
            findings.append(Finding("RESULT-PHI-001", "block", f"Column {name!r} is PHI.", {"column": name}))
            continue
        hits = sum(1 for row in rows if isinstance(row[i], str)
                   and (SSN.search(row[i]) or EMAIL.search(row[i]) or PHONE.search(row[i])))
        if hits:
            findings.append(Finding("RESULT-PHI-001", "block", f"Column {name!r} has {hits} value(s) that look like "
                                    "an SSN, e-mail address or phone number.", {"column": name, "values": hits}))
    return findings


def tenant_scan(columns, rows, flags, scope: tuple[str, ...] | None, tenant_names: set[str]) -> list[Finding]:
    if scope is None:
        return []
    allowed = set(scope)
    findings = []
    for i, name in enumerate(columns):
        if not (flags[i].tenant or name in tenant_names):
            continue
        outside = sorted({str(row[i]) for row in rows if row[i] is not None and str(row[i]) not in allowed})
        if outside:
            findings.append(Finding("RESULT-TENANT-001", "block", f"{len(outside)} client(s) in column {name!r} are "
                                    "outside this user's scope.", {"column": name, "clients": len(outside)}))
    return findings


# ---- suppress ---------------------------------------------------------------------------------------------------
def suppress_small_cells(columns, rows, flags, min_cell_size: int):
    """Drop rows whose member/person count is 1..min_cell_size-1. Returns (rows, finding or None)."""
    person = [i for i, f in enumerate(flags) if f.person]
    if not person or min_cell_size <= 1:
        return rows, None
    kept, dropped = [], 0
    for row in rows:
        small = any(isinstance(row[i], (int, float)) and not isinstance(row[i], bool) and 0 < row[i] < min_cell_size
                    for i in person)
        if small:
            dropped += 1
        else:
            kept.append(row)
    if not dropped:
        return rows, None
    names = [columns[i] for i in person]
    return kept, Finding("RESULT-CELL-001", "suppress", f"{dropped} row(s) suppressed: fewer than {min_cell_size} "
                         f"members/people in {', '.join(names)}.", {"rows": dropped, "columns": names,
                                                                     "min_cell_size": min_cell_size})


# ---- warn -------------------------------------------------------------------------------------------------------
def row_count_check(columns, rows, flags, max_clients: int | None, scope: tuple[str, ...] | None) -> list[Finding]:
    limit = len(scope) if scope is not None else max_clients
    if limit is None:
        return []
    findings = []
    for i, name in enumerate(columns):
        if flags[i].tenant:
            distinct = len({row[i] for row in rows if row[i] is not None})
            if distinct > limit:
                findings.append(Finding("RESULT-ROWS-001", "warn", f"{distinct} distinct clients in {name!r}; at most "
                                        f"{limit} expected.", {"column": name, "value": distinct, "limit": limit}))
        elif CLIENT_COUNT_NAME.search(name):
            too_big = [v for v in _numbers(rows, i) if v > limit]
            if too_big:
                findings.append(Finding("RESULT-ROWS-001", "warn", f"{name!r} = {max(too_big):g} clients; at most "
                                        f"{limit} expected.", {"column": name, "value": max(too_big), "limit": limit}))
    return findings


def money_check(columns, rows, flags, max_median_multiple: float, min_values: int) -> list[Finding]:
    findings = []
    for i, name in enumerate(columns):
        if not (flags[i].usd or name.lower().endswith("_usd")):
            continue
        values = [v for v in _numbers(rows, i) if v > 0]
        if len(values) < min_values:
            continue
        median = statistics.median(values)
        outliers = [v for v in values if v > max_median_multiple * median]
        if outliers:
            findings.append(Finding("RESULT-MONEY-001", "warn", f"{len(outliers)} value(s) in {name!r} are more than "
                                    f"{max_median_multiple:g}x the column median ({median:,.2f}).",
                                    {"column": name, "outliers": len(outliers), "median": median}))
    return findings


def null_key_check(columns, rows, flags, key_names: set[str]) -> list[Finding]:
    findings = []
    for i, name in enumerate(columns):
        if flags[i].tenant or name in key_names:
            nulls = sum(1 for row in rows if row[i] is None)
            if nulls:
                findings.append(Finding("RESULT-KEY-001", "warn", f"{nulls} row(s) have no {name!r}.",
                                        {"column": name, "nulls": nulls}))
    return findings


def reconcile(columns, rows, control: ControlTotal) -> list[Finding]:
    if control.column not in columns:
        return [Finding("RESULT-CTRL-001", "warn", f"{control.label}: column {control.column!r} is not in the result.",
                        {"column": control.column})]
    total = sum(_numbers(rows, columns.index(control.column)))
    gap = abs(total - control.expected)
    if gap > control.rel_tol * abs(control.expected):
        return [Finding("RESULT-CTRL-001", "warn", f"{control.label}: {control.column} sums to {total:,.2f}, expected "
                        f"{control.expected:,.2f} (off by {gap / abs(control.expected or 1):.1%}).",
                        {"column": control.column, "total": total, "expected": control.expected})]
    return []


# ---- SQL hazards ------------------------------------------------------------------------------------------------
def sql_hazards(tree: exp.Expression | None, outputs: list[tuple[str, ColInfo]], views: list[str], *,
                as_of: date | None = None, provisional_days: int = 0) -> list[Finding]:
    if tree is None:
        return []
    findings = []
    viewset = set(views)
    owed = [name for name, info in outputs if info.usd and OWED_NAME.search(name)]
    if owed and viewset & FULL_AMOUNT_VIEWS:
        findings.append(Finding("RESULT-HAZARD-001", "clarify", "No governed column holds an amount owed or paid back: "
                                "amount_usd is the full charge and denied_usd the denied part, so either would "
                                "overstate it. Ask which amount is meant.", {"columns": owed}))
    if "bills_view" in viewset and any(PMPM_NAME.search(name) for name, _ in outputs):
        findings.append(Finding("RESULT-HAZARD-001", "warn", "PMPM computed from bill lines can double-count members "
                                "billed twice in a month; pmpm_monthly is the governed source.",
                                {"view": "bills_view"}))
    if as_of is not None and provisional_days > 0:
        cutoff = as_of - timedelta(days=provisional_days)
        recent = [d for d in _date_literals(tree) if d > cutoff]
        if recent:
            findings.append(Finding("RESULT-HAZARD-001", "note", f"Includes dates after {cutoff.isoformat()}: the last "
                                    f"{provisional_days} days are provisional (late-posted records still arrive).",
                                    {"cutoff": cutoff.isoformat()}))
    return findings


def _date_literals(tree: exp.Expression) -> list[date]:
    out = []
    for literal in tree.find_all(exp.Literal):
        if literal.is_string and re.fullmatch(r"\d{4}-\d{2}-\d{2}", literal.this):
            try:
                out.append(date.fromisoformat(literal.this))
            except ValueError:
                continue
    return out


def join_keys(layer) -> set[str]:
    """Non-PHI column names used in the layer's join conditions (they must not come back null)."""
    keys = set()
    for name in layer.views():
        view = layer.view(name)
        phi = set(view.phi_columns)
        for join in view.joins:
            for side in join.condition.split("="):
                column = side.strip().split(".")[-1]
                if column and column not in phi:
                    keys.add(column)
    return keys
