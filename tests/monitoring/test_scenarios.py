"""Drift scenarios: data_shift on a frame, schema_change in a scenario connection, question_drift in the log."""
import pandas as pd
import pytest

from nsh_pipeline.monitoring.scenarios import (
    drift_question,
    month_questions,
    period_seed,
    scenario_connection,
    scenario_settings,
    shift_frame,
)
from nsh_pipeline.semantic.warehouse import connect


def test_scenarios_come_from_params(repo_params):
    assert scenario_settings(repo_params, "baseline") == {}
    assert scenario_settings(repo_params, "data_shift")["amount_multiplier"] == 1.8
    with pytest.raises(ValueError, match="unknown scenario"):
        scenario_settings(repo_params, "flood")


def test_data_shift_scales_amounts_and_moves_categories(repo_params):
    frame = pd.DataFrame({"amount_usd": [10.0] * 100, "service_category": ["Medical"] * 80 + ["Dental"] * 20})
    shifted = shift_frame(frame, scenario_settings(repo_params, "data_shift"), seed=1)
    assert (shifted["amount_usd"] == 18.0).all()
    assert (shifted["service_category"] == "Dental").sum() == 45                   # 20 + 25 points of 100
    assert (frame["service_category"] == "Dental").sum() == 20                     # the input is not changed
    again = shift_frame(frame, scenario_settings(repo_params, "data_shift"), seed=1)
    assert again.equals(shifted)


def test_data_shift_ignores_absent_columns():
    frame = pd.DataFrame({"status": ["Approved"] * 3})
    assert shift_frame(frame, {"amount_multiplier": 2, "category_shift": {"Dental": 0.5}}, 1).equals(frame)


def test_baseline_uses_the_warehouse_itself(monitoring_data):
    con, changes = scenario_connection(monitoring_data["warehouse"], {})
    try:
        assert changes == [] and con.execute("SELECT current_database()").fetchone()[0] == "arp"
    finally:
        con.close()


def test_schema_change_renames_and_drops_without_touching_the_warehouse(repo_params, monitoring_data):
    con, changes = scenario_connection(monitoring_data["warehouse"], scenario_settings(repo_params, "schema_change"))
    try:
        columns = [r[0] for r in con.execute("DESCRIBE swipes_view").fetchall()]
        assert "expense_category" in columns and "service_category" not in columns
        assert "sla_breached" not in [r[0] for r in con.execute("DESCRIBE tickets_view_qs").fetchall()]
        assert con.execute("SELECT COUNT(*) FROM swipes_view").fetchone()[0] > 0
        assert sorted(changes) == ["dropped tickets_view_qs.sla_breached",
                                   "renamed swipes_view.service_category -> expense_category"]
    finally:
        con.close()
    original = connect(monitoring_data["warehouse"])
    try:
        assert "service_category" in [r[0] for r in original.execute("DESCRIBE swipes_view").fetchall()]
    finally:
        original.close()


def test_schema_change_entries_must_name_a_view(monitoring_data):
    with pytest.raises(ValueError, match="view.column"):
        scenario_connection(monitoring_data["warehouse"], {"drop": ["sla_breached"]})


def test_month_questions_are_seeded_and_drift_replaces_a_share():
    pool = [f"question {i} about swipes" for i in range(50)]
    plain = month_questions(pool, "2025-05", sample_size=40, seed=42)
    assert plain == month_questions(pool, "2025-05", sample_size=40, seed=42) and set(plain) <= set(pool)
    assert plain != month_questions(pool, "2025-04", sample_size=40, seed=42)
    drifted = month_questions(pool, "2025-05", sample_size=40, seed=42,
                              settings={"share": 0.5, "domains": ["shield_rules", "recoupment_channels"]})
    assert sum(q not in pool for q in drifted) == 20
    assert any("shield rules" in q for q in drifted) and any("recoupment channels" in q for q in drifted)


def test_month_questions_with_domains_follow_the_question_sets_mix():
    """Decision 155: a quiet month's log mirrors the question set's domain mix (largest remainder, no repeats)."""
    from collections import Counter
    pool = [f"cards question {i}" for i in range(33)] + [f"risk question {i}" for i in range(20)]
    pool += [f"billing question {i}" for i in range(33)]
    domains = ["cards"] * 33 + ["risk"] * 20 + ["billing"] * 33
    month = month_questions(pool, "2025-05", sample_size=60, seed=42, domains=domains)
    assert len(month) == 60 and len(set(month)) == 60 and set(month) <= set(pool)
    counts = Counter(q.split()[0] for q in month)
    assert counts == {"cards": 23, "billing": 23, "risk": 14}  # 60 x 33/86, 33/86, 20/86, rounded to 60
    assert month == month_questions(pool, "2025-05", sample_size=60, seed=42, domains=domains)
    assert month != month_questions(pool, "2025-04", sample_size=60, seed=42, domains=domains)
    drifted = month_questions(pool, "2025-05", sample_size=60, seed=42, domains=domains,
                              settings={"share": 0.5, "domains": ["shield_rules"]})
    assert sum(q not in pool for q in drifted) == 30
    with pytest.raises(ValueError, match="one domain per question"):
        month_questions(pool, "2025-05", sample_size=10, seed=42, domains=domains[:-1])


def test_every_month_of_the_golden_questions_is_quiet_and_risk_is_covered():
    """The real question set (risk included): no month's representative sample drifts, and no risk question is
    'uncovered' now that swipe_risk is in the semantic layer."""
    from nsh_pipeline.monitoring import llm_checks
    from nsh_pipeline.semantic.golden import load_source
    from nsh_pipeline.semantic.layer import load_semantic_layer
    questions = load_source("evals/golden_source.yaml")
    matcher = llm_checks.DomainMatcher(load_semantic_layer())
    assert "risk" in {q["domain"] for q in questions} and "risk" in matcher.words
    assert all(matcher.domain(q["question"]) != llm_checks.UNCOVERED for q in questions if q["domain"] == "risk")
    reference = [q["question"] for q in questions]
    domains = [q["domain"] for q in questions]
    for period in (str(p) for p in pd.period_range("2022-07", "2025-06", freq="M")):
        month = month_questions(reference, period, sample_size=60, seed=42, domains=domains)
        result = llm_checks.question_drift(month, reference, matcher, max_js=0.20, max_uncovered=0.10)
        assert not result["drifted"], (period, result["js_distance"])
        assert result["reference_mix"].get("risk", 0) > 0


def test_drift_questions_and_period_seeds_are_deterministic():
    assert drift_question("shield_rules", "2025-05", 0) == "How many shield rules were recorded in 2025-05?"
    assert period_seed(42, "2025-05") == period_seed(42, "2025-05") != period_seed(42, "2025-06")
