"""Checkpoint A: the published guard interface (Verdict, rule ids, tenants, settings) and its JSON examples."""
import json
from pathlib import Path

import pytest

from nsh_pipeline.guard import rules
from nsh_pipeline.guard.settings import guard_settings
from nsh_pipeline.guard.sql import Verdict, reject, validate
from nsh_pipeline.guard.tenants import UserContext, load_tenants, needs_tenant_filter, scope_of

EXAMPLES = Path(__file__).resolve().parents[2] / "docs" / "examples"
VERDICT_KEYS = {"ok", "sql_safe", "reasons", "rule_ids"}


def test_verdict_has_the_published_fields():
    verdict = reject(("GUARD-STMT-002", "no writes"))
    assert set(verdict.to_dict()) == VERDICT_KEYS
    assert verdict.ok is False and verdict.sql_safe is None


@pytest.mark.parametrize("kwargs, message", [
    ({"ok": True, "sql_safe": None}, "must carry sql_safe"),
    ({"ok": False, "sql_safe": "SELECT 1", "rule_ids": ["GUARD-STMT-001"]}, "must not carry sql_safe"),
    ({"ok": False, "sql_safe": None}, "at least one rule id"),
    ({"ok": False, "sql_safe": None, "rule_ids": ["GUARD-NOPE-999"]}, "unknown rule ids"),
])
def test_verdict_rejects_inconsistent_states(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Verdict(**kwargs)


def test_rule_ids_are_unique_well_formed_and_described():
    ids = list(rules.RULES)
    assert len(ids) == len(set(ids))
    for rule_id, rule in rules.RULES.items():
        assert rule_id == rule.rule_id
        assert rule.kind in {"reject", "rewrite", "result"}
        assert rule_id.split("-")[0] in {"GUARD", "RESULT"}
        assert rules.describe(rule_id)
    assert set(rules.active_rule_ids("rewrite")) == {"GUARD-TENANT-001", "GUARD-ORG-001", "GUARD-LIMIT-001"}
    with pytest.raises(KeyError):
        rules.describe("GUARD-TYPO-001")


def test_guard_settings_reads_params(repo_params, settings):
    assert settings["row_cap"] == repo_params["api"]["max_rows"]  # one row cap for the app and the guard
    assert settings["min_cell_size"] == 11
    assert set(settings["tenant_roles"]) == {"broker", "client"}
    with pytest.raises(ValueError, match="no 'guard' section"):
        guard_settings({})
    with pytest.raises(ValueError, match="missing"):
        guard_settings({"guard": {"dialect": "duckdb"}})


def test_tenant_partitions_cover_every_role(settings):
    users = load_tenants(settings)
    assert {u.role for u in users.values()} == {"internal", "broker", "client"}
    for user in users.values():
        assert needs_tenant_filter(user, settings) == (user.role != "internal")
        assert (user.scope == ()) == (user.role == "internal")
    broker = users["broker.north@example.com"]
    assert scope_of(broker) == ("a00000000000000000000001", "a00000000000000000000002")
    # a client user's scope sits inside a broker's book, and the two brokers do not overlap
    assert set(users["client.one@example.com"].client_ids) <= set(broker.client_ids)
    assert not set(broker.client_ids) & set(users["broker.south@example.com"].client_ids)


@pytest.mark.parametrize("entry, message", [
    ({"role": "admin"}, "role"),
    ({"role": "broker"}, "needs client_ids"),
])
def test_tenant_partitions_are_checked(entry, message):
    with pytest.raises(ValueError, match=message):
        load_tenants({"tenants": {"x@example.com": entry}})


def test_validator_reads_params_when_no_settings_are_given(layer):
    """The published call validate(sql, user, layer) works without passing settings (params.yaml -> guard)."""
    user = UserContext("internal.analyst@example.com", "internal")
    verdict = validate("SELECT COUNT(*) AS swipe_count FROM swipes_view", user, layer)
    assert verdict.ok and verdict.sql_safe.endswith("LIMIT 1000")
    assert not validate("DROP VIEW swipes_view", user, layer).ok


@pytest.mark.parametrize("name", ["verdict_ok.json", "verdict_rejected.json"])
def test_verdict_examples_match_the_contract(name, layer, settings):
    example = json.loads((EXAMPLES / name).read_text(encoding="utf-8"))
    verdict = Verdict(**example["verdict"])  # raises on unknown rule ids or inconsistent states
    assert set(verdict.to_dict()) == VERDICT_KEYS
    assert len(verdict.reasons) == len(verdict.rule_ids)
    user = example["input"]["user"]
    actual = validate(example["input"]["sql"], UserContext(user["user_id"], user["role"], tuple(user["client_ids"])),
                      layer, settings=settings)
    assert actual == verdict  # the published example is exactly what the validator returns
