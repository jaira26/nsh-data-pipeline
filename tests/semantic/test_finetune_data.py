import json
import re

import pytest

from nsh_pipeline.semantic.finetune_data import all_templates, build_finetune_data
from nsh_pipeline.semantic.golden import load_questions, normalize_sql
from nsh_pipeline.semantic.warehouse import connect


def read_pairs(out_dir):
    pairs = {}
    for split in ("train", "validation"):
        with open(out_dir / f"{split}.jsonl", encoding="utf-8") as fh:
            pairs[split] = [json.loads(line) for line in fh]
    return pairs


@pytest.fixture(scope="module")
def finetune_dir(layer, warehouse_path, questions_path, tmp_path_factory):
    out = tmp_path_factory.mktemp("finetune")
    build_finetune_data(layer, warehouse_path, questions_path, out, seed=7, validation_share=0.2)
    return out


def test_records_follow_the_interface(finetune_dir):
    pairs = read_pairs(finetune_dir)
    assert pairs["train"]
    for record in pairs["train"] + pairs["validation"]:
        assert set(record) == {"id", "question", "schema_context_views", "sql", "template_id"}


def test_every_sql_runs_and_returns_rows(finetune_dir, warehouse_path):
    con = connect(warehouse_path)
    for record in read_pairs(finetune_dir)["train"]:
        assert con.execute(record["sql"]).fetchall()


def test_no_test_question_leaks_into_the_pairs(finetune_dir, questions_path):
    test = load_questions(questions_path, split="test")
    assert test
    templates = {q["template_id"] for q in test if q["template_id"]}
    sqls = {normalize_sql(q["golden_sql"]) for q in test}
    texts = {q["question"].lower() for q in test}
    pairs = read_pairs(finetune_dir)
    for record in pairs["train"] + pairs["validation"]:
        assert record["template_id"] not in templates
        assert normalize_sql(record["sql"]) not in sqls
        assert record["question"].lower() not in texts


def test_a_template_never_straddles_splits(finetune_dir):
    pairs = read_pairs(finetune_dir)
    train = {p["template_id"] for p in pairs["train"]}
    validation = {p["template_id"] for p in pairs["validation"]}
    assert validation and not train & validation


def test_ids_are_unique(finetune_dir):
    pairs = read_pairs(finetune_dir)
    ids = [p["id"] for p in pairs["train"] + pairs["validation"]]
    assert len(ids) == len(set(ids))


def test_no_phi_column_in_any_sql(finetune_dir, layer):
    phi = {c for cols in layer.phi_columns().values() for c in cols}
    pairs = read_pairs(finetune_dir)
    for record in pairs["train"] + pairs["validation"]:
        words = set(re.findall(r"[a-z_]+", record["sql"].lower()))
        assert not words & phi, record["sql"]


def test_same_seed_same_output(layer, warehouse_path, questions_path, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    build_finetune_data(layer, warehouse_path, questions_path, a, seed=7, validation_share=0.2)
    build_finetune_data(layer, warehouse_path, questions_path, b, seed=7, validation_share=0.2)
    for name in ("train.jsonl", "validation.jsonl", "summary.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes()


def test_max_pairs_caps_the_output(layer, warehouse_path, questions_path, tmp_path):
    info = build_finetune_data(layer, warehouse_path, questions_path, tmp_path, max_pairs=10)
    assert info["pairs"] <= 10 + 2  # the last template may add its remaining paraphrases


def test_templates_cover_every_view(layer, warehouse_path):
    views = {t.views[0] for t in all_templates(layer, connect(warehouse_path))}
    assert views == set(layer.views())
