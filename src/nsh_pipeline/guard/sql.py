"""SQL validator: the only gate between generated SQL and the warehouse (task assigner 4.3, scoping FR-4).

    from nsh_pipeline.guard.sql import validate
    verdict = validate(sql, user, layer)             # user: role + client_ids; layer: load_semantic_layer()
    if verdict.ok:
        con.execute(verdict.sql_safe)                # never the original sql (or use guard.execute.execute)
    else:
        repair_prompt(verdict.reasons)               # one repair, then fail safe (FR-4)

Verdict (published interface; JSON examples in docs/examples/verdict_*.json):
    ok        True when the query may run
    sql_safe  the SQL to execute: re-rendered from the parsed tree with the tenant filter and LIMIT injected by code.
              None when ok is False. Callers must execute sql_safe, never the SQL they passed in.
    reasons   readable sentences, one per rule_id, in the same order
    rule_ids  ok=False: the reject rules the query broke; ok=True: the rewrite rules applied
              (GUARD-TENANT-001, GUARD-ORG-001, GUARD-LIMIT-001). Ids are listed in guard/rules.py.

Checks run in stages; each stage reports every problem it finds, so the one repair sees all of them:
    1 parse            exactly one parseable statement                         GUARD-PARSE-001/002
    2 statement        a read-only SELECT (or UNION of SELECTs)                GUARD-STMT-001/002/003
    3 user             a known role; broker/client users have a scope          GUARD-TENANT-002/004
    4 sources/funcs    governed views, no file/http/catalog access, no *       GUARD-SRC-*, GUARD-FN-001, GUARD-COL-002
    5 columns          every column known to the semantic layer                GUARD-COL-001
    6 lineage          no PHI in the result, no PHI/tenant literal lookups     GUARD-PHI-001/002, GUARD-TENANT-003
then the rewrites (tenant filter, excluded orgs, LIMIT) on the parsed tree.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.errors import OptimizeError, ParseError
from sqlglot.optimizer.qualify import qualify

from nsh_pipeline.guard.lineage import ColInfo, Lineage, Relation
from nsh_pipeline.guard.rewrite import enforce_limit, governed_references, inject_filters
from nsh_pipeline.guard.rules import RULES, describe
from nsh_pipeline.guard.tenants import ROLES, scope_of

WRITE_NODES = (exp.Insert, exp.Update, exp.Delete, exp.Create, exp.Drop, exp.Alter, exp.Merge, exp.TruncateTable)
ADMIN_NODES = (exp.Pragma, exp.Set, exp.Attach, exp.Detach, exp.Copy, exp.Install, exp.Command, exp.Use)
QUERY_NODES = (exp.Select, exp.SetOperation)

INTERNAL_SCHEMAS = {"base", "meta", "information_schema", "pg_catalog", "temp", "system"}
INTERNAL_PREFIXES = ("duckdb_", "pragma_", "sqlite_", "pg_")
# Functions that read files/URLs, reach the catalog or the process environment, or run SQL text.
BLOCKED_FUNCTION_PREFIXES = ("read_", "duckdb_", "pragma_", "sqlite_", "iceberg_", "delta_", "parquet_", "postgres_",
                             "mysql_", "http")
BLOCKED_FUNCTIONS = {"glob", "getenv", "query", "query_table", "sniff_csv", "csv_scan", "json_scan", "which_secret",
                     "current_setting", "set_setting", "load_extension", "install", "load", "checkpoint",
                     "force_checkpoint", "enable_profiling", "disable_profiling", "columns", "system", "shell",
                     "export_database", "import_database"}
PATH_LIKE = re.compile(r"(://|/|\\|\.(csv|parquet|json|jsonl|ndjson|db|duckdb|txt|xlsx|tsv)$)", re.IGNORECASE)


@dataclass(frozen=True)
class Verdict:
    ok: bool
    sql_safe: str | None
    reasons: list[str] = field(default_factory=list)
    rule_ids: list[str] = field(default_factory=list)

    def __post_init__(self):
        unknown = [r for r in self.rule_ids if r not in RULES]
        if unknown:
            raise ValueError(f"Verdict names unknown rule ids {unknown}")
        if self.ok and self.sql_safe is None:
            raise ValueError("an ok Verdict must carry sql_safe")
        if not self.ok and self.sql_safe is not None:
            raise ValueError("a rejected Verdict must not carry sql_safe")
        if not self.ok and not self.rule_ids:
            raise ValueError("a rejected Verdict must name at least one rule id")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Analysis:
    """Everything the validator learned; guard.execute uses outputs (by position) for the result checks."""
    verdict: Verdict
    outputs: list[tuple[str, ColInfo]] = field(default_factory=list)
    tree: exp.Expression | None = None          # the qualified tree (None when rejected before qualification)
    views: list[str] = field(default_factory=list)


def reject(*rule_reasons: tuple[str, str]) -> Verdict:
    """A rejection from (rule_id, detail) pairs; each reason = the rule's summary + the detail."""
    return Verdict(ok=False, sql_safe=None, reasons=[_reason(i, d) for i, d in rule_reasons],
                   rule_ids=[i for i, _ in rule_reasons])


def _reason(rule_id: str, detail: str) -> str:
    summary = describe(rule_id)
    return f"{summary} {detail}".strip() if detail else summary


def _dedupe(problems: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """One entry per rule id, details joined, first-seen order."""
    merged: dict[str, list[str]] = {}
    for rule_id, detail in problems:
        details = merged.setdefault(rule_id, [])
        if detail and detail not in details:
            details.append(detail)
    return [(rule_id, ("Found: " + "; ".join(details) + ".") if details else "") for rule_id, details in merged.items()]


# ---- stages -------------------------------------------------------------------------------------------------------
def _parse(sql: str, dialect: str):
    if not isinstance(sql, str) or not sql.strip():
        return None, [("GUARD-PARSE-001", "the SQL is empty")]
    try:
        statements = [s for s in sqlglot.parse(sql, dialect=dialect) if s is not None]
    except (ParseError, ValueError) as err:
        return None, [("GUARD-PARSE-001", str(err).splitlines()[0][:200])]
    if len(statements) != 1:
        return None, [("GUARD-PARSE-002", f"{len(statements)} statements")]
    return statements[0], []


def _statement_kind(tree: exp.Expression) -> list[tuple[str, str]]:
    kind = type(tree).__name__.upper()
    if isinstance(tree, WRITE_NODES) or tree.find(*WRITE_NODES) is not None:
        return [("GUARD-STMT-002", kind)]
    if isinstance(tree, ADMIN_NODES) or tree.find(*ADMIN_NODES) is not None:
        word = tree.this if isinstance(tree, exp.Command) else kind
        return [("GUARD-STMT-003", str(word).upper())]
    if not isinstance(tree, QUERY_NODES):
        return [("GUARD-STMT-001", kind)]
    return []


def _user_problems(user, settings) -> list[tuple[str, str]]:
    role = getattr(user, "role", None)
    if role not in ROLES or role not in set(settings["internal_roles"]) | set(settings["tenant_roles"]):
        return [("GUARD-TENANT-004", f"role {role!r}")]
    if role in settings["tenant_roles"] and not scope_of(user):
        return [("GUARD-TENANT-002", f"{role} user without client_ids")]
    return []


def _function_name(func: exp.Func) -> str:
    return (func.name if isinstance(func, exp.Anonymous) else func.sql_name()).lower()


def _blocked_function(name: str) -> bool:
    return name in BLOCKED_FUNCTIONS or name.startswith(BLOCKED_FUNCTION_PREFIXES)


def _source_problems(tree: exp.Expression, layer) -> list[tuple[str, str]]:
    problems = []
    governed = set(layer.views())
    cte_names = {cte.alias for cte in tree.find_all(exp.CTE)}
    for name in sorted(cte_names & governed):
        problems.append(("GUARD-SRC-001", f"a CTE named {name!r} would shadow the governed view"))
    for table in tree.find_all(exp.Table):
        target = table.this
        if isinstance(target, exp.Func):  # table function: read_csv(...), duckdb_tables(), glob(...)
            name = _function_name(target)
            rule = "GUARD-SRC-003" if name.startswith(INTERNAL_PREFIXES) else "GUARD-SRC-002"
            problems.append((rule, f"{name}()"))
            continue
        if not isinstance(target, exp.Identifier):
            problems.append(("GUARD-SRC-002", table.sql("duckdb")))
            continue
        name, db, catalog = table.name, table.db, table.catalog
        if PATH_LIKE.search(name):
            problems.append(("GUARD-SRC-002", f"'{name}'"))
        elif db.lower() in INTERNAL_SCHEMAS or catalog.lower() in INTERNAL_SCHEMAS or name.lower().startswith(
                INTERNAL_PREFIXES) or name.lower() in {"information_schema", "pg_catalog"}:
            problems.append(("GUARD-SRC-003", table.sql("duckdb")))
        elif not db and name in cte_names:
            continue
        elif name not in governed or (db and db.lower() != "main") or catalog:
            problems.append(("GUARD-SRC-001", table.sql("duckdb")))
    for func in tree.find_all(exp.Func):
        if isinstance(func.parent, exp.Table):
            continue
        name = _function_name(func)
        if _blocked_function(name):
            problems.append(("GUARD-FN-001", f"{name}()"))
    for projection in _all_projections(tree):
        if isinstance(projection, exp.Star) or (isinstance(projection, exp.Column) and isinstance(projection.this,
                                                                                                    exp.Star)):
            problems.append(("GUARD-COL-002", projection.sql("duckdb")))
    return problems


def _all_projections(tree):
    for select in tree.find_all(exp.Select):
        yield from select.expressions


def _root_projections(tree: exp.Expression) -> list[exp.Expression]:
    while isinstance(tree, exp.SetOperation):
        tree = tree.left
    return list(tree.expressions) if isinstance(tree, exp.Select) else []


def _unaliased(node: exp.Expression) -> str:
    return (node.this if isinstance(node, exp.Alias) else node).sql("duckdb")


def _schema(layer) -> dict[str, dict[str, str]]:
    return {v: {c.name: c.type for c in layer.columns(v)} for v in layer.views()}


def _qualify(tree, layer, dialect):
    try:
        return qualify(tree.copy(), schema=_schema(layer), dialect=dialect, validate_qualify_columns=True,
                       quote_identifiers=False, identify=False), []
    except OptimizeError as err:
        return None, [("GUARD-COL-001", str(err).split(". Line")[0])]


def _tokens(name: str) -> tuple[str, ...]:
    return tuple(t for t in re.split(r"[^a-z0-9]+", name.lower()) if t)


def _names_identifier(column: str, identifiers: list[tuple[str, ...]]) -> bool:
    """True when the column's name is an identifier name or contains one as whole underscore-separated tokens
    (member_ssn has ssn; member_date_of_birth has date_of_birth). Never a substring: client_name has no
    identifier in it, because first_name / member_name need both tokens."""
    tokens = _tokens(column)
    return any(tokens[i:i + len(ident)] == ident for ident in identifiers for i in range(len(tokens)))


def _personal_identifiers(tree, layer, settings) -> list[tuple[str, str]]:
    """GUARD-PHI-001 for unknown columns named like direct identifiers (params.yaml -> guard.phi_identifier_names).

    Called only when the query already fails the column check (GUARD-COL-001), and it looks only at columns no
    governed view has and no alias in the query defines: the warehouse never loads names, SSNs, dates of birth and
    the like, so asking for one fails as an unknown column, and this adds why. A real column is never refused here.
    """
    identifiers = [_tokens(n) for n in settings.get("phi_identifier_names") or () if _tokens(n)]
    if not identifiers:
        return []
    known = {c.name.lower() for v in layer.views() for c in layer.columns(v)}
    known |= {a.alias.lower() for a in tree.find_all(exp.Alias) if a.alias}
    known |= {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    asked = sorted({c.name for c in tree.find_all(exp.Column)
                    if c.name and c.name.lower() not in known and _names_identifier(c.name, identifiers)})
    if not asked:
        return []
    return [("GUARD-PHI-001", f"Requested {', '.join(asked)}: direct identifiers are never loaded into the "
                              "warehouse")]


def relations(layer, settings) -> dict[str, Relation]:
    """Governed view -> Relation with lineage flags from the layer (phi, unit) and params (person counts)."""
    person = settings.get("person_counts") or {}
    grain_views = set(person.get("grain_views") or ())
    count_columns = person.get("columns") or {}
    out = {}
    for name in layer.views():
        view = layer.view(name)
        cols = {c.name: ColInfo(phi=c.phi, usd=(c.unit == "USD"), tenant=(c.name == view.tenant_column),
                                person=c.name in (count_columns.get(name) or ()))
                for c in view.columns}
        out[name] = Relation(cols, person_grain=name in grain_views)
    return out


# ---- entry points -------------------------------------------------------------------------------------------------
def analyze(sql: str, user, layer, *, settings: dict | None = None) -> Analysis:
    """Validate ``sql`` and keep what was learned (output lineage) for the result checks."""
    if settings is None:
        from nsh_pipeline.config import load_params
        from nsh_pipeline.guard.settings import guard_settings
        settings = guard_settings(load_params())
    dialect = settings["dialect"]

    tree, problems = _parse(sql, dialect)
    if problems:
        return Analysis(reject(*_dedupe(problems)))
    problems = _statement_kind(tree) or _user_problems(user, settings)
    if problems:
        return Analysis(reject(*_dedupe(problems)))
    problems = _source_problems(tree, layer)
    if problems:
        return Analysis(reject(*_dedupe(problems)))
    qualified, problems = _qualify(tree, layer, dialect)
    if problems:
        return Analysis(reject(*_dedupe(problems + _personal_identifiers(tree, layer, settings))))

    scope = scope_of(user) if user.role in settings["tenant_roles"] else None
    lineage = Lineage(relations(layer, settings), scope).run(qualified)
    problems = [(f.rule_id, f.detail) for f in lineage.findings]
    projections = _root_projections(qualified)
    phi_out = [_unaliased(projections[i]) if i < len(projections) else name
               for i, (name, info) in enumerate(lineage.outputs) if info.phi]
    if phi_out or lineage.order_phi:
        detail = ", ".join(phi_out + [f"ORDER BY {o}" for o in lineage.order_phi])
        problems.insert(0, ("GUARD-PHI-001", detail))
    if problems:
        return Analysis(reject(*_dedupe(problems)), outputs=lineage.outputs, tree=qualified)

    # rewrites, on the parsed (unqualified) tree so the SQL stays readable
    safe = tree.copy()
    views = sorted({t.name for t in governed_references(safe, set(layer.views()))})
    safe, applied = inject_filters(safe, layer, scope=scope,
                                   org_exclusion_views=set(settings.get("views_without_org_exclusion") or ()))
    safe, old_limit = enforce_limit(safe, int(settings["row_cap"]))
    rule_ids, reasons = [], []
    if "GUARD-TENANT-001" in applied:
        rule_ids.append("GUARD-TENANT-001")
        reasons.append(f"{describe('GUARD-TENANT-001')} {', '.join(sorted(set(applied['GUARD-TENANT-001'])))} "
                       f"limited to {len(scope)} client(s).")
    if "GUARD-ORG-001" in applied:
        rule_ids.append("GUARD-ORG-001")
        reasons.append(f"{describe('GUARD-ORG-001')} {', '.join(sorted(set(applied['GUARD-ORG-001'])))}.")
    if old_limit is not None:
        rule_ids.append("GUARD-LIMIT-001")
        before = f"was {old_limit}" if old_limit else "none given"
        reasons.append(f"{describe('GUARD-LIMIT-001')} LIMIT {settings['row_cap']} ({before}).")
    sql_safe = safe.sql(dialect=dialect, comments=False)
    return Analysis(Verdict(ok=True, sql_safe=sql_safe, reasons=reasons, rule_ids=rule_ids),
                    outputs=lineage.outputs, tree=qualified, views=views)


def validate(sql: str, user, layer, *, settings: dict | None = None) -> Verdict:
    """Check ``sql`` for ``user`` against the semantic ``layer``; return a Verdict (see module docstring)."""
    return analyze(sql, user, layer, settings=settings).verdict
