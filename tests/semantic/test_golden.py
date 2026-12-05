import json
import re
from collections import Counter

import pytest

from nsh_pipeline.semantic.golden import (
    DIFFICULTIES,
    SPLIT_PATTERN,
    SPLITS,
    assign_splits,
    check_questions,
    load_questions,
    load_source,
    normalize_sql,
    run_query,
)
from nsh_pipeline.semantic.warehouse import connect

FIELDS = {"id", "question", "domain", "difficulty", "split", "golden_plan", "golden_sql", "expected", "tolerance",
          "template_id"}


def fake_questions(n_per_stratum=10):
    return [{"id": f"{d}-{lvl}-{i:02d}", "domain": d, "difficulty": lvl}
            for d in ("cards", "claims") for lvl in DIFFICULTIES for i in range(n_per_stratum)]


def test_splits_are_60_20_20_in_every_stratum():
    questions = fake_questions()
    splits = assign_splits(questions)
    for stratum in {(q["domain"], q["difficulty"]) for q in questions}:
        counts = Counter(splits[q["id"]] for q in questions if (q["domain"], q["difficulty"]) == stratum)
        assert counts == {"dev": 6, "validation": 2, "test": 2}


def test_splits_are_deterministic_and_order_free():
    questions = fake_questions(7)
    assert assign_splits(questions) == assign_splits(list(reversed(questions)))


def test_source_file_is_valid(layer):
    questions = load_source("evals/golden_source.yaml")
    check_questions(questions, layer)
    assert len(questions) >= 10


def test_duplicate_ids_and_sql_are_rejected(layer):
    q = load_source("evals/golden_source.yaml")[0]
    with pytest.raises(ValueError, match="duplicate"):
        check_questions([q, dict(q)], layer)
    with pytest.raises(ValueError, match="same SQL"):
        check_questions([q, dict(q, id="other")], layer)


def test_plan_views_must_be_governed(layer):
    q = dict(load_source("evals/golden_source.yaml")[0])
    q["golden_plan"] = {"views": ["base.swipes"]}
    with pytest.raises(KeyError):
        check_questions([q], layer)


def test_every_golden_sql_runs_and_has_an_expected_result(questions_path):
    records = load_questions(questions_path)
    assert len(records) == len(load_source("evals/golden_source.yaml"))
    for record in records:
        assert set(record) == FIELDS
        assert record["split"] in SPLITS
        assert record["expected"]["row_count"] == len(record["expected"]["rows"])


def test_expected_matches_a_fresh_run(questions_path, warehouse_path):
    con = connect(warehouse_path)
    for record in load_questions(questions_path):
        assert run_query(con, record["golden_sql"]) == record["expected"]


def test_load_questions_filters_one_split(questions_path):
    test = load_questions(questions_path, split="test")
    assert test and {q["split"] for q in test} == {"test"}


def test_output_is_json_lines_with_lf(questions_path):
    raw = questions_path.read_bytes()
    assert b"\r\n" not in raw
    for line in raw.decode().splitlines():
        json.loads(line)


def test_normalize_sql():
    assert normalize_sql("SELECT  1\n FROM x;") == normalize_sql("select 1 from x")


# --- the full golden set (final phase: ~200 questions, 6 domains x 3 difficulties) ---------------------------

CORE_DOMAINS = ("cards", "eligibility", "claims", "support", "billing", "reserves")


def test_golden_set_covers_every_domain_and_difficulty():
    questions = load_source("evals/golden_source.yaml")
    assert len(questions) >= 190
    counts = Counter((q["domain"], q["difficulty"]) for q in questions)
    for domain in CORE_DOMAINS:
        for difficulty in DIFFICULTIES:
            assert counts[(domain, difficulty)] >= 10, (domain, difficulty)


def test_every_stratum_has_test_and_validation_questions():
    questions = load_source("evals/golden_source.yaml")
    splits = assign_splits(questions)
    for domain in CORE_DOMAINS:
        for difficulty in DIFFICULTIES:
            ids = [q["id"] for q in questions if (q["domain"], q["difficulty"]) == (domain, difficulty)]
            assert {"dev", "validation", "test"} <= {splits[i] for i in ids}, (domain, difficulty)


def test_mlr_report_is_a_golden_question():
    questions = load_source("evals/golden_source.yaml")
    mlr = [q for q in questions if "MLR report" in q["question"]]
    assert len(mlr) == 1
    metrics = set(mlr[0]["golden_plan"]["metrics"])
    assert {"medical_loss_ratio", "overall_claims_pmpm", "overall_premium_pmpm"} <= metrics


def test_golden_sql_never_touches_phi_columns(layer):
    phi = {c.name for v in layer.views() for c in layer.columns(v) if c.phi}
    for q in load_source("evals/golden_source.yaml"):
        used = set(re.findall(r"[a-z_]+", q["golden_sql"].lower()))
        assert not used & phi, q["id"]


def test_template_ids_name_real_templates(layer, warehouse_path):
    from nsh_pipeline.semantic.finetune_data import all_templates

    known = {t.template_id for t in all_templates(layer, connect(warehouse_path))}
    for q in load_source("evals/golden_source.yaml"):
        tid = q.get("template_id")
        if tid and not tid.startswith("in_month|"):  # in_month ids depend on the months in the data
            assert tid in known, (q["id"], tid)


def test_every_golden_plan_matches_its_own_sql(layer):
    """Golden SQL must score 1.0 plan accuracy: the plan is what the engine's extractor reads from the SQL."""
    from nsh_pipeline.evals.plan import plan_differences
    from nsh_pipeline.nl2sql.plan import extract_plan

    wrong = {q["id"]: plan_differences(extract_plan(q["golden_sql"], layer), q["golden_plan"])
             for q in load_source("evals/golden_source.yaml")}
    assert not {qid: keys for qid, keys in wrong.items() if keys}


def test_risk_questions_cover_every_difficulty_and_keep_other_splits():
    """20 risk questions (a multiple of the 10-slot split pattern, so no other question changes split)."""
    questions = load_source("evals/golden_source.yaml")
    risk = [q for q in questions if q["domain"] == "risk"]
    assert len(risk) == 20 and len(risk) % len(SPLIT_PATTERN) == 0
    assert all("swipe_risk" in q["golden_plan"]["views"] for q in risk)
    splits = assign_splits(questions)
    for difficulty in DIFFICULTIES:
        ids = [q["id"] for q in risk if q["difficulty"] == difficulty]
        assert {"dev", "validation", "test"} <= {splits[i] for i in ids}, difficulty


def test_risk_demo_report_is_a_golden_question():
    """Conference demo report 6: clients with the most high-risk swipes this month."""
    questions = load_source("evals/golden_source.yaml")
    demo = [q for q in questions if q["question"].startswith("Which 10 clients have the most high-risk swipes")]
    assert len(demo) == 1 and "predicted_denied" in demo[0]["golden_plan"]["filters"]
