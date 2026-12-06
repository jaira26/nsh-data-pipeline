"""Stable rule ids for the SQL validator and the result checks.

Every rejection or finding names one of these ids plus a readable reason. Ids are part of the published interface
(Kalpan's repair prompt, Het's audit log and the eval reports key on them): never renumber or reuse one; retire an
id by leaving it here with ``retired=True``.

Rule families
    GUARD-PARSE-*   the text is not one parseable statement
    GUARD-STMT-*    statement kind (FR-4: no writes, no DDL/PRAGMA/ATTACH/COPY)
    GUARD-SRC-*     sources: governed views only, no file/http table functions, no internal schemas
    GUARD-COL-*     columns: known columns only, no SELECT *
    GUARD-PHI-*     PHI (contract A1 via the semantic layer's phi flags)
    GUARD-TENANT-*  tenant isolation for broker and client roles
    GUARD-LIMIT-*   row cap
    GUARD-FN-*      dangerous scalar functions
    RESULT-*        post-execution result checks (FR-7)
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    rule_id: str
    kind: str          # "reject" (query never runs), "rewrite" (query is changed and runs), "result" (after run)
    summary: str       # one line, shown to users and fed back to the LLM for its one repair
    source: str        # where the rule comes from (scoping FR-4 / FR-7, contract section, task assigner)
    retired: bool = False


RULES: dict[str, Rule] = {r.rule_id: r for r in (
    # --- parsing / statement kind (FR-4 rule 5) ---
    Rule("GUARD-PARSE-001", "reject", "The SQL could not be parsed as DuckDB SQL.", "FR-4"),
    Rule("GUARD-PARSE-002", "reject", "Exactly one statement is allowed (no ';'-separated batches).", "FR-4"),
    Rule("GUARD-STMT-001", "reject", "Only a read-only SELECT is allowed.", "FR-4 rule 5"),
    Rule("GUARD-STMT-002", "reject", "Writes and DDL are not allowed (INSERT, UPDATE, DELETE, CREATE, DROP, "
         "ALTER, ...).", "FR-4 rule 5"),
    Rule("GUARD-STMT-003", "reject", "PRAGMA, SET, ATTACH, DETACH, COPY, EXPORT, INSTALL and LOAD are not allowed.",
         "FR-4 rule 5"),
    # --- sources (FR-4 rule 1) ---
    Rule("GUARD-SRC-001", "reject", "Only governed views from the semantic layer may be queried.", "FR-4 rule 1"),
    Rule("GUARD-SRC-002", "reject", "Table functions that read files or URLs are not allowed (read_csv, read_parquet, "
         "glob, http/s3 paths, ...).", "FR-4 rule 5"),
    Rule("GUARD-SRC-003", "reject", "Internal schemas (base, meta, information_schema, pg_catalog, duckdb_*) and "
         "catalog probes are not allowed.", "FR-4 rule 1"),
    # --- columns (FR-4 rules 1, 3) ---
    Rule("GUARD-COL-001", "reject", "Unknown column: every column must exist in the semantic layer for its view.",
         "FR-4 rule 1"),
    Rule("GUARD-COL-002", "reject", "SELECT * is not allowed: name the columns the report needs.", "FR-4 rule 3"),
    # --- PHI (FR-4 rule 3, contract A1, scoping 9.2) ---
    Rule("GUARD-PHI-001", "reject", "A PHI column may not reach the result (final SELECT output or top-level "
         "ORDER BY). Aggregate it instead, e.g. COUNT(DISTINCT member_id).", "FR-4 rule 3; A1"),
    Rule("GUARD-PHI-002", "reject", "A PHI column may not be compared to a literal value (no lookups of one person).",
         "scoping 9.2"),
    # --- tenant isolation (FR-4 rule 2) ---
    Rule("GUARD-TENANT-001", "rewrite", "Tenant filter injected by code for broker and client roles.", "FR-4 rule 2"),
    Rule("GUARD-TENANT-002", "reject", "This user has no client scope, so no tenant filter can be applied.",
         "FR-4 rule 2"),
    Rule("GUARD-TENANT-003", "reject", "The query names a client outside this user's scope.", "FR-4 rule 2"),
    Rule("GUARD-TENANT-004", "reject", "Unknown role: only internal, broker and client users may query.",
         "scoping 9.2"),
    Rule("GUARD-ORG-001", "rewrite", "Excluded organisations (NS Demo, NSAI) filtered out of a view that does not "
         "already exclude them.", "A0 rule 2"),
    # --- row cap (FR-4 rule 4) ---
    Rule("GUARD-LIMIT-001", "rewrite", "LIMIT added or lowered to the row cap.", "FR-4 rule 4"),
    # --- functions ---
    Rule("GUARD-FN-001", "reject", "Function not allowed (system, file, environment or extension functions).",
         "FR-4 rule 5"),
    # --- result checks (FR-7) ---
    Rule("RESULT-PHI-001", "result", "A returned column is PHI or a value looks like an SSN, date of birth, e-mail or "
         "phone number.", "FR-7; scoping 10"),
    Rule("RESULT-TENANT-001", "result", "A returned client is outside this user's scope; the result is withheld.",
         "scoping 10"),
    Rule("RESULT-CELL-001", "result", "Rows whose member/person count is below the minimum cell size were "
         "suppressed.", "scoping 9.2"),
    Rule("RESULT-ROWS-001", "result", "Row count outside the expected range for this kind of result.", "FR-7 rule 1"),
    Rule("RESULT-MONEY-001", "result", "A money value is about 100x the others in its column (cents read as "
         "dollars?).", "FR-7 rule 2; A4"),
    Rule("RESULT-KEY-001", "result", "A join key that must be present is null.", "FR-7 rule 3"),
    Rule("RESULT-CTRL-001", "result", "The result does not reconcile to its control total.", "FR-7 rule 4"),
    Rule("RESULT-HAZARD-001", "result", "Known data hazard pattern (see note).", "FR-7 rule 5; section 14 / A8"),
    # --- execution limits (FR-4 rule 4; enforced while the query runs, not only by the LIMIT rewrite) ---
    Rule("RESULT-TIMEOUT-001", "result", "The query ran longer than the timeout and was stopped.", "FR-4 rule 4"),
    Rule("RESULT-LIMIT-001", "result", "More rows came back than the row cap; only the first row_cap rows are "
         "returned.", "FR-4 rule 4"),
)}


def describe(rule_id: str) -> str:
    """The rule's readable summary (raises KeyError for an unknown id, so typos fail loudly in tests)."""
    return RULES[rule_id].summary


def active_rule_ids(kind: str | None = None) -> list[str]:
    """Every non-retired rule id, optionally of one kind (reject | rewrite | result)."""
    return sorted(r.rule_id for r in RULES.values() if not r.retired and (kind is None or r.kind == kind))
