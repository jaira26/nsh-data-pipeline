import json
from collections import Counter

import pytest

from nsh_pipeline.semantic.golden import (
    DIFFICULTIES,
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
