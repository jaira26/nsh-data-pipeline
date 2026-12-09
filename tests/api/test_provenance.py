"""Provenance around an answer (views, measures, checks, steps, confidence), the guarded golden stand-in,
the catalog and the local user switch."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from nsh_pipeline.api.app import DEFAULTS, create_app
from nsh_pipeline.api.auth import User, load_users, resolve_user
from nsh_pipeline.api.catalog import build_catalog
from nsh_pipeline.api.engine import FakeEngine, GoldenEngine, answer_fields
from nsh_pipeline.api.provenance import (
    PIPELINE, checks_from_guard, confidence, pipeline_steps, sql_measures, sql_views,
)
from nsh_pipeline.config import load_params
from nsh_pipeline.guard.settings import guard_settings
from nsh_pipeline.semantic.layer import load_semantic_layer
from tests.fixtures.tiny_warehouse import CLIENTS, build_tiny_warehouse

ROOT = Path(__file__).resolve().parents[2]
DENIAL_SQL = ("SELECT service_category, AVG(CASE WHEN status = 'Denied' THEN 1.0 ELSE 0.0 END) AS denial_rate "
              "FROM swipes_view GROUP BY service_category ORDER BY service_category")
QUESTION = "What is the swipe denial rate for each service category?"
INTERNAL = User("analyst@example.com", "internal")
BROKER = User("broker.north@example.com", "broker", tuple(CLIENTS[:2]))


# --- SQL provenance --------------------------------------------------------------------------------

def test_views_are_the_governed_tables_read_not_ctes():
    sql = ("WITH m AS (SELECT client_id, SUM(claims_paid_usd) AS claims FROM pmpm_monthly GROUP BY client_id) "
           "SELECT c.state, SUM(m.claims) AS claims FROM m JOIN clients_view c ON m.client_id = c.client_id "
           "GROUP BY c.state")
    assert sql_views(sql) == ["pmpm_monthly", "clients_view"]
    assert sql_views(sql, {"clients_view"}) == ["clients_view"]
    assert sql_views("not sql at all (") == [] and sql_views(None) == []


def test_measures_resolve_through_ctes_and_take_the_metric_label():
    sql = ("WITH m AS (SELECT state, SUM(claims_paid_usd) / NULLIF(SUM(premium_usd), 0) AS mlr FROM t "
           "GROUP BY state) SELECT state, m.mlr AS medical_loss_ratio FROM m")
    measures = sql_measures(sql, ["state", "medical_loss_ratio"])
    assert measures == [{"column": "medical_loss_ratio", "expression": "SUM(claims_paid_usd) / NULLIF(SUM("
                         "premium_usd), 0)", "label": None, "unit": None}]
    labelled = sql_measures(DENIAL_SQL, ["service_category", "denial_rate"],
                            {"denial_rate": {"label": "swipe denial rate", "unit": "ratio"}})
    assert labelled[0]["label"] == "swipe denial rate" and labelled[0]["expression"].startswith("AVG(CASE")
    assert sql_measures(None, ["a"]) == []


# --- checks, steps, confidence ---------------------------------------------------------------------

RAJ_OK = {"source": "nsh_pipeline.guard", "verdict": "pass", "rule_ids": ["GUARD-LIMIT-001"], "notes": [],
          "suppressed_rows": 0}


def test_checks_for_an_internal_user_and_a_broker():
    internal = {c["label"]: c["status"] for c in checks_from_guard(RAJ_OK, "internal", "ok")}
    assert internal["read-only SELECT"] == "passed" and internal["all clients · internal role"] == "passed"
    assert internal["row cap"] == "applied" and internal["money units checked"] == "passed"
    broker = checks_from_guard({**RAJ_OK, "rule_ids": ["GUARD-TENANT-001", "GUARD-ORG-001", "RESULT-CELL-001"]},
                               "broker", "ok")
    statuses = {c["label"]: c["status"] for c in broker}
    assert statuses["tenant filter injected"] == "applied" and statuses["excluded orgs filtered"] == "applied"
    assert statuses["small cells suppressed"] == "warning" and "small cells checked" not in statuses
    assert all(c["detail"] for c in broker)  # every pill explains itself (Raj's rule summary)


def test_blocked_and_builtin_checks():
    blocked = checks_from_guard({"source": "nsh_pipeline.guard", "verdict": "block",
                                 "rule_ids": ["GUARD-PHI-001"]}, "internal", "refused")
    assert blocked == [{"rule_id": "GUARD-PHI-001", "label": "blocked: GUARD-PHI-001", "status": "blocked",
                        "detail": blocked[0]["detail"]}]
    builtin = checks_from_guard({"passed": True, "reasons": []}, "internal", "ok")
    assert builtin[0]["status"] == "passed" and "built-in" in builtin[0]["label"]
    assert checks_from_guard(None, "internal", "ok") == []


@pytest.mark.parametrize("fields, expected", [
    ({"status": "ok"}, ["done"] * 7),
    ({"status": "clarify"}, ["done", "stopped"] + ["skipped"] * 5),
    ({"status": "clarify", "sql_generated": "SELECT"}, ["done"] * 3 + ["stopped"] + ["skipped"] * 3),
    ({"status": "refused"}, ["done", "failed"] + ["skipped"] * 5),
    ({"status": "refused", "sql_generated": "SELECT"}, ["done"] * 3 + ["failed"] + ["skipped"] * 3),
    ({"status": "failed"}, ["done"] * 2 + ["failed"] + ["skipped"] * 4),
    ({"status": "failed", "sql_generated": "S", "sql_executed": "S"}, ["done"] * 4 + ["failed"] + ["skipped"] * 2),
])
def test_pipeline_steps(fields, expected):
    steps = pipeline_steps(fields, [])
    assert [s["name"] for s in steps] == list(PIPELINE) and [s["status"] for s in steps] == expected


def test_steps_carry_the_engine_latencies():
    steps = pipeline_steps({"status": "ok", "intent": {"latency_ms": {"llm": 900.0, "execute": 12.5}}}, [])
    assert {s["name"]: s["ms"] for s in steps}["Generate SQL"] == 900.0
    assert {s["name"]: s["ms"] for s in steps}["Execute"] == 12.5


def test_confidence_is_a_rule_on_the_checks():
    passed = checks_from_guard(RAJ_OK, "internal", "ok")
    assert confidence({"status": "ok", "attempts": 1}, passed, 0) == ("high", ["every check passed on the first "
                                                                               "attempt"])
    level, reasons = confidence({"status": "ok", "attempts": 2, "truncated": True}, passed, 3)
    assert level == "medium" and len(reasons) == 3
    assert confidence({"status": "ok"}, [], 0)[0] == "medium"  # no validator ran
    assert confidence({"status": "refused"}, passed, 0) == (None, [])


# --- the golden stand-in through Raj's guard -------------------------------------------------------

@pytest.fixture(scope="module")
def guarded_engine():
    layer = load_semantic_layer()
    questions = [{"id": "q1", "question": QUESTION, "golden_sql": DENIAL_SQL}]
    settings = guard_settings(load_params(ROOT / "params.yaml"))
    settings = {**settings, "min_cell_size": 1}
    return GoldenEngine(questions, build_tiny_warehouse(layer), data_version="d", layer=layer,
                        guard_settings=settings)


def test_guarded_golden_engine_scopes_brokers_and_reports_the_guard(guarded_engine):
    internal = guarded_engine.ask(QUESTION, INTERNAL)
    broker = guarded_engine.ask(QUESTION, BROKER)
    assert internal.status == broker.status == "ok" and guarded_engine.guarded
    assert broker.guard["source"] == "nsh_pipeline.guard" and "GUARD-TENANT-001" in broker.guard["rule_ids"]
    assert "client_id IN" in broker.sql_executed and "client_id IN" not in internal.sql_executed
    fields = answer_fields(broker)
    assert fields["guard"]["verdict"] == "pass" and fields["intent"]["latency_ms"]["execute"] >= 0


def test_guarded_golden_engine_reruns_any_validated_sql(guarded_engine):
    rerun = guarded_engine.run_sql("SELECT state, COUNT(*) AS clients FROM clients_view GROUP BY state", BROKER)
    assert rerun.status == "ok" and rerun.row_count == 2
    refused = guarded_engine.run_sql("DELETE FROM swipes_view", INTERNAL)
    assert refused.status == "refused" and refused.guard["verdict"] == "block"


# --- the API: provenance in /ask, the catalog, the user switch -------------------------------------

USERS = {"analyst@example.com": {"role": "internal"},
         "broker.north@example.com": {"role": "broker", "client_ids": CLIENTS[:2]}}


def test_ask_response_carries_provenance(guarded_engine):
    settings = {**DEFAULTS, "users": USERS, "data_version": "data-v2.0", "report_templates": []}
    client = TestClient(create_app(settings, guarded_engine, catalog=build_catalog({}, [], info={})))
    body = client.post("/ask", json={"question": QUESTION}, headers={"X-Dev-User": "broker.north@example.com"}).json()
    assert body["status"] == "ok" and body["engine"] == "golden" and body["views"] == ["swipes_view"]
    assert body["measures"][0]["column"] == "denial_rate"
    assert {"label": "tenant filter injected", "status": "applied"}.items() <= {
        k: v for c in body["checks"] if c["label"] == "tenant filter injected" for k, v in c.items()}.items()
    assert [s["status"] for s in body["steps"]] == ["done"] * 7 and body["confidence"] == "high"


def test_fake_engine_answers_have_no_checks_and_medium_confidence():
    settings = {**DEFAULTS, "users": USERS}
    body = TestClient(create_app(settings, FakeEngine())).post("/ask", json={"question": "Denials?"}).json()
    assert body["checks"] == [] and body["confidence"] == "medium" and body["engine"] == "fake"


def test_catalog_lists_the_semantic_layer_and_the_warehouse():
    templates = [{"name": "MLR", "domain": "reserves", "question": "q"}]
    info = {"as_of_date": "2025-06-15", "row_counts": {"base.clients": 62, "base.swipes": 10, "clients_view": 60}}
    catalog = build_catalog({}, templates, info=info)
    assert len(catalog["views"]) == 15 and len(catalog["metrics"]) == 71 and len(catalog["glossary"]) == 78
    assert catalog["phi_fields"] == 7 and catalog["clients_total"] == 60 and catalog["data_as_of"] == "2025-06-15"
    assert catalog["sources"] == [{"name": "clients", "rows": 62}, {"name": "swipes", "rows": 10}]
    reserves = next(d for d in catalog["domains"] if d["name"] == "reserves")
    assert reserves["templates"] == 1 and reserves["views"] == 3
    settings = {**DEFAULTS, "users": USERS}
    served = TestClient(create_app(settings, FakeEngine(), catalog=catalog)).get("/catalog").json()
    assert served["clients_total"] == 60


def test_whoami_and_the_local_user_switch():
    settings = {**DEFAULTS, "users": USERS}
    client = TestClient(create_app(settings, FakeEngine(), catalog={"clients_total": 60}))
    me = client.get("/whoami").json()
    assert me["role"] == "internal" and me["clients_visible"] == 60 and len(me["switchable_users"]) == 2
    broker = client.get("/whoami", headers={"X-Dev-User": "broker.north@example.com"}).json()
    assert broker["role"] == "broker" and broker["clients_visible"] == 2
    assert client.get("/whoami", headers={"X-Dev-User": "nobody@example.com"}).status_code == 403


def test_the_user_switch_is_ignored_behind_iap():
    users = load_users(USERS)
    signed_in = {"x-goog-authenticated-user-email": "accounts.google.com:analyst@example.com",
                 "x-dev-user": "broker.north@example.com"}
    assert resolve_user(signed_in, users, trust_iap_header=True, dev_user=None).role == "internal"
    settings = {**DEFAULTS, "users": USERS, "trust_iap_header": True}
    me = TestClient(create_app(settings, FakeEngine())).get("/whoami", headers=signed_in).json()
    assert me["role"] == "internal" and me["switchable_users"] == []


# --- how the answer got here: the engine's trace, the plan of the SQL, the definitions ---------------

class _TracedEngine:
    """An engine that logs its steps like Kalpan's (one repair) and reports the plan in its intent."""
    name, data_version, layer = "nl2sql", "d", None
    STEPS = [{"step": "understand", "status": "done", "ms": 0.0, "detail": {"views": ["swipes_view"], "examples": 2}},
             {"step": "generate", "status": "done", "ms": 812.4, "detail": {"attempt": 1, "action": "sql"}},
             {"step": "validate", "status": "block", "ms": 0.0, "detail": {"reasons": ["Unknown column"]}},
             {"step": "repair", "status": "done", "ms": 0.0, "detail": {"attempt": 2, "reason": "Unknown column"}},
             {"step": "generate", "status": "done", "ms": 640.0, "detail": {"attempt": 2, "action": "sql"}},
             {"step": "validate", "status": "pass", "ms": 0.0, "detail": {}},
             {"step": "execute", "status": "done", "ms": 9.5, "detail": {"rows": 2}}]

    def ask(self, question, user, *, history=None):
        from nsh_pipeline.api.engine import EngineAnswer
        plan = {"views": ["swipes_view"], "metrics": ["denial_rate"], "dimensions": ["service_category"],
                "filters": [], "time_range": None, "order_by": ["denial_rate desc"]}
        return EngineAnswer(question=question, status="ok", sql_generated=DENIAL_SQL, sql_executed=DENIAL_SQL,
                            columns=["service_category", "denial_rate"], rows=[["Dental", 0.17], ["Vision", 0.15]],
                            row_count=2, attempts=2, steps=self.STEPS, intent={"action": "sql", **plan},
                            definitions={"metrics": [{"name": "denial_rate", "label": "swipe denial rate"}],
                                         "views": [], "terms": []})


def test_answer_fields_read_the_engine_steps_and_definitions():
    class Bare:
        status, question = "ok", "q"
    assert answer_fields(Bare())["steps"] == [] and answer_fields(Bare())["definitions"] == {}
    traced = _TracedEngine().ask("q", INTERNAL)
    fields = answer_fields(traced)
    assert [s["step"] for s in fields["steps"]][:3] == ["understand", "generate", "validate"]
    assert fields["definitions"]["metrics"][0]["name"] == "denial_rate"


def test_ask_response_passes_the_engine_trace_plan_and_definitions_through():
    settings = {**DEFAULTS, "users": USERS}
    body = TestClient(create_app(settings, _TracedEngine())).post("/ask", json={"question": "Denials?"}).json()
    assert [s["step"] for s in body["trace"]] == [s["step"] for s in _TracedEngine.STEPS]
    assert body["trace"][1]["ms"] == 812.4 and body["trace"][3]["detail"]["reason"] == "Unknown column"
    assert body["plan"]["dimensions"] == ["service_category"] and body["plan"]["order_by"] == ["denial_rate desc"]
    assert body["definitions"]["metrics"][0]["label"] == "swipe denial rate"


def test_engines_without_a_trace_still_get_the_plan_and_definitions_from_the_sql(guarded_engine):
    settings = {**DEFAULTS, "users": USERS, "report_templates": []}
    client = TestClient(create_app(settings, guarded_engine, catalog=build_catalog({}, [], info={})))
    body = client.post("/ask", json={"question": QUESTION}).json()
    assert body["trace"] == [] and body["plan"]["views"] == ["swipes_view"]
    assert body["plan"]["dimensions"] == ["service_category"] and "denial_rate" in body["plan"]["metrics"]
    assert [m["name"] for m in body["definitions"]["metrics"]] == ["denial_rate"]
    assert any(t["term"] == "service category" for t in body["definitions"]["terms"])
    fake = TestClient(create_app(settings, FakeEngine())).post("/ask", json={"question": "Denials?"}).json()
    assert fake["trace"] == [] and fake["plan"] is None and fake["definitions"] == {}


def test_plan_and_definitions_helpers_degrade_without_a_layer_or_parseable_sql():
    from nsh_pipeline.api.provenance import answer_definitions, answer_plan
    layer = load_semantic_layer()
    assert answer_plan({"metrics": ["m"], "dimensions": [], "time_range": None}, None) == {"metrics": ["m"],
                                                                                          "dimensions": []}
    assert answer_plan(None, DENIAL_SQL) is None and answer_plan({}, "not sql (", layer) is None
    assert answer_definitions({}, None, "q") == {}
    kept = {"metrics": [{"name": "x"}], "views": None, "terms": []}
    assert answer_definitions(kept, None, "q", layer) == {"metrics": [{"name": "x"}], "views": [], "terms": []}
