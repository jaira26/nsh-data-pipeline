"""Stable rule ids for the SQL validator and the result checks.

Every rejection or finding names one of these ids plus a readable reason. Each rule has two texts: ``summary`` (precise,
in SQL terms: fed to the LLM's one repair and written to the audit log) and ``plain`` (one sentence without SQL terms
or values, shown to users: the app's refusal card and Trust & governance panel, via ``plain_reasons`` in the guard
dict; see guard/explain.py). Ids are part of the published interface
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
    plain: str = ""    # one sentence in plain words for users (no SQL terms, never a value from the query)


RULES: dict[str, Rule] = {r.rule_id: r for r in (
    # --- parsing / statement kind (FR-4 rule 5) ---
    Rule("GUARD-PARSE-001", "reject", "The SQL could not be parsed as DuckDB SQL.", "FR-4",
         plain="The question could not be turned into a query the system understands."),
    Rule("GUARD-PARSE-002", "reject", "Exactly one statement is allowed (no ';'-separated batches).", "FR-4",
         plain="Only one question can be answered at a time."),
    Rule("GUARD-STMT-001", "reject", "Only a read-only SELECT is allowed.", "FR-4 rule 5",
         plain="Reports can only read data; they cannot run commands."),
    Rule("GUARD-STMT-002", "reject", "Writes and DDL are not allowed (INSERT, UPDATE, DELETE, CREATE, DROP, "
         "ALTER, ...).", "FR-4 rule 5",
         plain="Reports can only read data; changing or deleting data is not allowed."),
    Rule("GUARD-STMT-003", "reject", "PRAGMA, SET, ATTACH, DETACH, COPY, EXPORT, INSTALL and LOAD are not allowed.",
         "FR-4 rule 5",
         plain="Reports cannot change system settings or open other databases or files."),
    # --- sources (FR-4 rule 1) ---
    Rule("GUARD-SRC-001", "reject", "Only governed views from the semantic layer may be queried.", "FR-4 rule 1",
         plain="Only the approved reporting views can be used."),
    Rule("GUARD-SRC-002", "reject", "Table functions that read files or URLs are not allowed (read_csv, read_parquet, "
         "glob, http/s3 paths, ...).", "FR-4 rule 5",
         plain="Reports cannot read files or web addresses."),
    Rule("GUARD-SRC-003", "reject", "Internal schemas (base, meta, information_schema, pg_catalog, duckdb_*) and "
         "catalog probes are not allowed.", "FR-4 rule 1",
         plain="The system's internal tables are not available for reports."),
    # --- columns (FR-4 rules 1, 3) ---
    Rule("GUARD-COL-001", "reject", "Unknown column: every column must exist in the semantic layer for its view.",
         "FR-4 rule 1",
         plain="The question asks for a field the reporting views do not have."),
    Rule("GUARD-COL-002", "reject", "SELECT * is not allowed: name the columns the report needs.", "FR-4 rule 3",
         plain="Reports must name the fields they need instead of asking for everything."),
    # --- PHI (FR-4 rule 3, contract A1, scoping 9.2) ---
    Rule("GUARD-PHI-001", "reject", "A PHI column may not reach the result (final SELECT output or top-level "
         "ORDER BY). Aggregate it instead, e.g. COUNT(DISTINCT member_id).", "FR-4 rule 3; A1",
         plain="Personal member information (such as names, SSNs or dates of birth) is never shown; reports show "
               "totals and counts instead."),
    Rule("GUARD-PHI-002", "reject", "A PHI column may not be compared to a literal value (no lookups of one person).",
         "scoping 9.2",
         plain="Reports cannot look up one specific person."),
    # --- tenant isolation (FR-4 rule 2) ---
    Rule("GUARD-TENANT-001", "rewrite", "Tenant filter injected by code for broker and client roles.", "FR-4 rule 2",
         plain="Results were limited to the clients you are allowed to see."),
    Rule("GUARD-TENANT-002", "reject", "This user has no client scope, so no tenant filter can be applied.",
         "FR-4 rule 2",
         plain="Your account has no clients assigned, so no results can be shown."),
    Rule("GUARD-TENANT-003", "reject", "The query names a client outside this user's scope.", "FR-4 rule 2",
         plain="That client is outside the clients you are allowed to see."),
    Rule("GUARD-TENANT-004", "reject", "Unknown role: only internal, broker and client users may query.",
         "scoping 9.2",
         plain="Your account does not have a role that can run reports."),
    Rule("GUARD-ORG-001", "rewrite", "Excluded organisations (NS Demo, NSAI) filtered out of a view that does not "
         "already exclude them.", "A0 rule 2",
         plain="Internal test organisations were left out of the results."),
    # --- row cap (FR-4 rule 4) ---
    Rule("GUARD-LIMIT-001", "rewrite", "LIMIT added or lowered to the row cap.", "FR-4 rule 4",
         plain="The number of rows was capped to keep the report readable."),
    # --- functions ---
    Rule("GUARD-FN-001", "reject", "Function not allowed (system, file, environment or extension functions).",
         "FR-4 rule 5",
         plain="The report used a system function that is not allowed."),
    # --- result checks (FR-7) ---
    Rule("RESULT-PHI-001", "result", "A returned column is PHI or a value looks like an SSN, date of birth, e-mail or "
         "phone number.", "FR-7; scoping 10",
         plain="The result contained personal member information, so it was withheld."),
    Rule("RESULT-TENANT-001", "result", "A returned client is outside this user's scope; the result is withheld.",
         "scoping 10",
         plain="The result contained a client you are not allowed to see, so it was withheld."),
    Rule("RESULT-CELL-001", "result", "Rows whose member/person count is below the minimum cell size were "
         "suppressed.", "scoping 9.2",
         plain="Groups with very few members were hidden to protect privacy."),
    Rule("RESULT-ROWS-001", "result", "Row count outside the expected range for this kind of result.", "FR-7 rule 1",
         plain="The number of rows looks unusual for this kind of report; check before using it."),
    Rule("RESULT-MONEY-001", "result", "A money value is about 100x the others in its column (cents read as "
         "dollars?).", "FR-7 rule 2; A4",
         plain="Some dollar amounts look about 100 times too large; check the units before using them."),
    Rule("RESULT-KEY-001", "result", "A join key that must be present is null.", "FR-7 rule 3",
         plain="Some rows are missing an identifier they should have."),
    Rule("RESULT-CTRL-001", "result", "The result does not reconcile to its control total.", "FR-7 rule 4",
         plain="The totals do not match the control total; check before using them."),
    Rule("RESULT-HAZARD-001", "result", "Known data hazard pattern (see note).", "FR-7 rule 5; section 14 / A8",
         plain="Read the note: this data has a known pitfall."),
    # --- execution limits (FR-4 rule 4; enforced while the query runs, not only by the LIMIT rewrite) ---
    Rule("RESULT-TIMEOUT-001", "result", "The query ran longer than the timeout and was stopped.", "FR-4 rule 4",
         plain="The report took too long and was stopped."),
    Rule("RESULT-LIMIT-001", "result", "More rows came back than the row cap; only the first row_cap rows are "
         "returned.", "FR-4 rule 4",
         plain="Only the first rows are shown; the full result was larger."),
)}


def describe(rule_id: str) -> str:
    """The rule's readable summary (raises KeyError for an unknown id, so typos fail loudly in tests)."""
    return RULES[rule_id].summary


def plain(rule_id: str) -> str:
    """The rule's sentence in plain words for users; KeyError for an unknown id."""
    return RULES[rule_id].plain


def active_rule_ids(kind: str | None = None) -> list[str]:
    """Every non-retired rule id, optionally of one kind (reject | rewrite | result)."""
    return sorted(r.rule_id for r in RULES.values() if not r.retired and (kind is None or r.kind == kind))
