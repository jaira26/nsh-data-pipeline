"""Section 12.5 (Raj): the guard's result in plain words, as ``plain_reasons`` in the engines' guard dict."""
import re
from types import SimpleNamespace

import pytest

from nsh_pipeline.api.engine import guard_info
from nsh_pipeline.guard import rules
from nsh_pipeline.guard.execute import execute
from nsh_pipeline.guard.explain import CLARIFY, FAILED, plain_reasons, sentences

# Words a member-support lead should not have to read: SQL, database and compliance jargon.
JARGON = re.compile(r"\b(sql|select|phi|ddl|pragma|limit|join|tenant|schema|duckdb|null|rewrite|lineage|"
                    r"literal|aggregate)\b", re.IGNORECASE)
# What must never reach plain_reasons: ids, echoed query values, the guard's "Found: ..." details, DB errors.
LEAKS = re.compile(r"a0{10,}\d|Found:|Error|Binder|Catalog|'[^' ]+'|\b(ssn|date_of_birth|members_view|client_id)\b")
OTHER_CLIENT = "a00000000000000000000003"
MAIN_KEYS = {"verdict", "reasons", "notes", "rule_ids", "suppressed_rows", "source"}


@pytest.mark.parametrize("rule_id", rules.active_rule_ids())
def test_every_active_rule_id_has_one_plain_sentence(rule_id):
    text = rules.plain(rule_id)
    assert text and text[0].isupper() and text.endswith("."), rule_id
    assert not JARGON.search(text), (rule_id, text)
    assert not LEAKS.search(text), (rule_id, text)
    assert text != rules.describe(rule_id)


def test_plain_sentences_are_distinct():
    texts = [rules.plain(r) for r in rules.active_rule_ids()]
    assert len(texts) == len(set(texts))


def test_unknown_rule_id_fails_loudly():
    with pytest.raises(KeyError):
        rules.plain("GUARD-NOPE-999")


def test_sentences_follow_rule_ids_in_order_without_repeats_or_unknown_ids():
    assert sentences(["GUARD-PHI-001", "GUARD-TENANT-003", "GUARD-PHI-001", "GUARD-NOPE-999"]) == [
        rules.plain("GUARD-PHI-001"), rules.plain("GUARD-TENANT-003")]


@pytest.mark.parametrize("status, rule_ids, expected", [
    ("failed", [], [FAILED]),
    ("failed", ["RESULT-TIMEOUT-001"], [rules.plain("RESULT-TIMEOUT-001")]),
    ("clarify", [], [CLARIFY]),
    ("ok", [], []),
])
def test_status_without_a_rule_gets_a_fixed_sentence(status, rule_ids, expected):
    assert plain_reasons(SimpleNamespace(status=status, rule_ids=rule_ids)) == expected


def _guard(sql, user, layer, con, settings):
    result = execute(sql, user, layer, con, settings=settings)
    return result, guard_info(result)


def test_demo_7a_broker_asking_for_another_client(broker, layer, con, settings):
    result, guard = _guard(f"SELECT claim_number, requested_usd FROM claims_view WHERE client_id = '{OTHER_CLIENT}' "
                           "AND is_open", broker, layer, con, settings)
    assert result.status == "refused" and guard["verdict"] == "block"
    assert guard["plain_reasons"] == [rules.plain("GUARD-TENANT-003")]
    assert OTHER_CLIENT in " ".join(guard["reasons"])           # the precise text keeps the detail ...
    assert not LEAKS.search(" ".join(guard["plain_reasons"]))   # ... plain words never echo it


def test_demo_7b_anyone_asking_for_ssns(internal, layer, con, settings):
    result, guard = _guard("SELECT ssn, date_of_birth FROM members_view", internal, layer, con, settings)
    assert result.status == "refused" and guard["verdict"] == "block"
    assert guard["rule_ids"][:2] == ["GUARD-COL-001", "GUARD-PHI-001"]          # unchanged: both rules
    assert len(guard["reasons"]) == 2 and guard["reasons"][0].startswith("Unknown column")
    assert guard["plain_reasons"] == [rules.plain("GUARD-PHI-001")]               # people are told only why
    assert not LEAKS.search(" ".join(guard["plain_reasons"]))


def test_guard_info_keeps_mains_keys_and_adds_plain_reasons(broker, layer, con, loose_settings):
    result, guard = _guard("SELECT client_id, COUNT(*) AS swipes FROM swipes_view GROUP BY client_id", broker, layer,
                           con, loose_settings)
    assert set(guard) == MAIN_KEYS | {"plain_reasons"}
    assert guard["verdict"] == "pass" and guard["source"] == "nsh_pipeline.guard"
    assert rules.plain("GUARD-TENANT-001") in guard["plain_reasons"]


def test_an_unknown_column_alone_keeps_its_sentence():
    unknown = SimpleNamespace(status="refused", rule_ids=["GUARD-COL-001"])
    assert plain_reasons(unknown) == [rules.plain("GUARD-COL-001")]


def test_a_database_error_never_reaches_plain_reasons():
    failed = SimpleNamespace(status="failed", rule_ids=[], error="Binder Error: column 'x' not found")
    assert plain_reasons(failed) == [FAILED]
