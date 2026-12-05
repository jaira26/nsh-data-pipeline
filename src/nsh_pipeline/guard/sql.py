"""SQL validator: the only gate between generated SQL and the warehouse (task assigner 4.3).

    from nsh_pipeline.guard.sql import validate
    verdict = validate(sql, user, layer)             # user: role + client_ids; layer: load_semantic_layer()
    if verdict.ok:
        con.execute(verdict.sql_safe)                # never the original sql
    else:
        repair_prompt(verdict.reasons)               # one repair, then fail safe (FR-4)

Verdict (published interface; JSON example in docs/examples/verdict.json):
    ok        True when the query may run
    sql_safe  the SQL to execute: re-rendered from the parsed tree with the tenant filter and LIMIT injected by code.
              None when ok is False. Callers must execute sql_safe, never the SQL they passed in.
    reasons   readable sentences, one per rule_id, in the same order
    rule_ids  ok=False: the reject rules the query broke; ok=True: the rewrite rules applied
              (GUARD-TENANT-001, GUARD-ORG-001, GUARD-LIMIT-001). Ids are listed in guard/rules.py.

CHECKPOINT A: interface stub. It fails closed (every query is rejected) so nothing can be wired to a validator that
does not validate yet. Checkpoint B replaces the body of ``validate``; the signature and Verdict stay.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from nsh_pipeline.guard.rules import RULES

STUB_RULE_ID = "GUARD-PARSE-001"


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


def reject(*rule_reasons: tuple[str, str]) -> Verdict:
    """A rejection from (rule_id, reason) pairs."""
    return Verdict(ok=False, sql_safe=None, reasons=[r for _, r in rule_reasons],
                   rule_ids=[i for i, _ in rule_reasons])


def validate(sql: str, user, layer, *, settings: dict | None = None) -> Verdict:
    """Check ``sql`` for ``user`` against the semantic ``layer``; return a Verdict (see module docstring)."""
    return reject((STUB_RULE_ID, "Validator stub (checkpoint A): every query is rejected until the validator "
                                 "is implemented."))
