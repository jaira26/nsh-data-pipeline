"""The LLM monitoring checks: schema drift vs the semantic layer, question coverage and drift, data-drift tests."""
import duckdb
import numpy as np
import pandas as pd

from nsh_pipeline.monitoring import llm_checks
from nsh_pipeline.monitoring.scenarios import drift_question, scenario_connection, scenario_settings
from nsh_pipeline.semantic.golden import load_questions
from nsh_pipeline.semantic.warehouse import connect


def test_the_warehouse_matches_the_semantic_layer(monitoring_data, layer):
    con = connect(monitoring_data["warehouse"])
    try:
        drift = llm_checks.schema_drift(con, layer)
    finally:
        con.close()
    assert drift == {"drifted": False, "missing_columns": [], "added_columns": [], "type_changes": [],
                     "missing_views": []}


def test_schema_change_is_detected(repo_params, monitoring_data, layer):
    con, _ = scenario_connection(monitoring_data["warehouse"], scenario_settings(repo_params, "schema_change"))
    try:
        drift = llm_checks.schema_drift(con, layer)
    finally:
        con.close()
    assert drift["drifted"]
    assert sorted(drift["missing_columns"]) == ["swipes_view.service_category", "tickets_view_qs.sla_breached"]
    assert drift["added_columns"] == ["swipes_view.expense_category"]


def test_type_changes_and_missing_views(layer):
    con = duckdb.connect(":memory:")
    columns = ", ".join(f'"{c.name}" {"VARCHAR" if c.name == "amount_usd" else c.type}'
                        for c in layer.columns("swipes_view"))
    con.execute(f"CREATE TABLE swipes_view ({columns})")
    drift = llm_checks.schema_drift(con, layer)
    assert drift["type_changes"] == [{"column": "swipes_view.amount_usd", "expected": "DOUBLE", "actual": "VARCHAR"}]
    assert "clients_view" in drift["missing_views"] and "clients_view.client_id" in drift["missing_columns"]


def test_golden_questions_are_covered_and_off_domain_ones_are_not(monitoring_data, layer):
    matcher = llm_checks.DomainMatcher(layer)
    questions = load_questions(monitoring_data["questions"])
    uncovered = [q["question"] for q in questions if matcher.domain(q["question"]) == llm_checks.UNCOVERED]
    assert len(uncovered) <= len(questions) * 0.02, uncovered
    agree = sum(matcher.domain(q["question"]) == q["domain"] for q in questions) / len(questions)
    assert agree > 0.7                                     # the matcher mostly finds the golden domain
    for domain in ("shield_rules", "recoupment_channels"):
        assert matcher.domain(drift_question(domain, "2025-05", 0)) == llm_checks.UNCOVERED


def test_question_drift_metrics(layer):
    matcher = llm_checks.DomainMatcher(layer)
    reference = ["How many card swipes were denied?", "What is the claim count by status?",
                 "How many support tickets breached the SLA?", "What is the premium billed per month?"]
    same = llm_checks.question_drift(reference, reference, matcher, max_js=0.2, max_uncovered=0.1)
    assert same["js_distance"] == 0.0 and same["uncovered_share"] == 0.0 and not same["drifted"]
    off = reference[:2] + [drift_question("shield_rules", "2025-05", i) for i in range(2)]
    drifted = llm_checks.question_drift(off, reference, matcher, max_js=0.2, max_uncovered=0.1)
    assert drifted["uncovered_share"] == 0.5 and drifted["js_distance"] > 0.2 and drifted["drifted"]
    assert drifted["domain_mix"]["uncovered"] == 0.5


def test_column_tests_and_summary():
    rng = np.random.default_rng(5)
    reference = pd.DataFrame({"x": rng.normal(0, 1, 300), "c": rng.choice(["a", "b"], 300)})
    current = pd.DataFrame({"x": rng.normal(2, 1, 100), "c": rng.choice(["a", "b"], 100)})
    tests = llm_checks.column_tests(reference, current, ["x"], ["c"], 0.05, prefix="v.")
    assert tests["v.x"]["test"] == "ks" and tests["v.x"]["drifted"]
    assert tests["v.c"]["test"] == "chi2" and not tests["v.c"]["drifted"]
    summary = llm_checks.summarize_drift(tests, 0.30)
    assert summary == {"share_drifted": 0.5, "drifted_columns": ["v.x"], "n_columns": 2, "drifted": True}
    assert llm_checks.summarize_drift({}, 0.3)["share_drifted"] is None


def test_month_frames_split_reference_and_current(monitoring_data):
    con = connect(monitoring_data["warehouse"])
    try:
        reference, current, periods = llm_checks.month_frames(con, "swipes_view", "service_date", ["amount_usd"],
                                                              "2025-05", 3)
        total = con.execute("SELECT COUNT(*) FROM swipes_view WHERE service_date >= DATE '2025-02-01' "
                            "AND service_date <= DATE '2025-05-31'").fetchone()[0]
    finally:
        con.close()
    assert periods == ["2025-02", "2025-03", "2025-04"]
    assert len(reference) + len(current) == total and len(current) > 30 and list(current.columns) == ["amount_usd"]
