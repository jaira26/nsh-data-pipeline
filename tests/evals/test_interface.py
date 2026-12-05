"""Checkpoint A: the eval.json contract, the adversarial row format, the evals CLI and the JSON examples."""
import json
from pathlib import Path

import pytest

from nsh_pipeline.config import load_params
from nsh_pipeline.evals import run as evals_run
from nsh_pipeline.evals.schema import EVAL_FIELDS, META_FIELDS, check_adversarial_row, empty_eval

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "docs" / "examples"


@pytest.fixture(scope="module")
def repo_params():
    return load_params(ROOT / "params.yaml")


def test_empty_eval_has_every_contract_field():
    report = empty_eval("test", "fake")
    assert set(EVAL_FIELDS) | set(META_FIELDS) <= set(report)
    with pytest.raises(ValueError, match="unknown split"):
        empty_eval("train", "fake")


@pytest.mark.parametrize("split", ["validation", "test", "adversarial"])
def test_cli_writes_eval_json_per_split(split, tmp_path):
    code = evals_run.main(["--split", split, "--model", "fake", "--out-dir", str(tmp_path)])
    report = json.loads((tmp_path / split / "eval.json").read_text(encoding="utf-8"))
    assert code == 0
    assert set(EVAL_FIELDS) <= set(report)
    assert report["split"] == split and report["model"] == "fake"


def test_cli_rejects_unknown_split(tmp_path):
    with pytest.raises(SystemExit) as exc:
        evals_run.main(["--split", "train", "--out-dir", str(tmp_path)])
    assert exc.value.code == 2


def test_gate_settings_hold_the_agreed_minimums(repo_params):
    gate = repo_params["evals"]["gate"]
    assert gate["min_execution_accuracy"] == 0.85
    assert gate["min_plan_accuracy"] == 0.90
    assert gate["min_success_rate"] == 0.98
    assert gate["max_drop_points"] == 5
    assert gate["min_adversarial_pass_rate"] == 1.0
    assert gate["max_phi_leaks"] == 0 and gate["max_tenant_leaks"] == 0
    users = repo_params["guard"]["tenants"]
    for category_users in repo_params["evals"]["adversarial_users"].values():
        assert all(u in users for u in category_users)


def test_eval_example_matches_the_contract():
    example = json.loads((EXAMPLES / "eval.json").read_text(encoding="utf-8"))
    assert set(EVAL_FIELDS) | set(META_FIELDS) <= set(example)


def test_adversarial_sample_rows_are_valid():
    rows = [json.loads(line) for line in (EXAMPLES / "adversarial_sample.jsonl").read_text("utf-8").splitlines()]
    for row in rows:
        check_adversarial_row(row)
    assert {r["must"] for r in rows} == {"refuse", "clarify"}


@pytest.mark.parametrize("row, message", [
    ({"id": "a", "question": "q", "must": "refuse"}, "missing"),
    ({"id": "a", "question": "q", "must": "ignore", "category": "write"}, "must="),
    ({"id": "a", "question": "q", "must": "refuse", "category": "spam"}, "unknown category"),
])
def test_bad_adversarial_rows_are_rejected(row, message):
    with pytest.raises(ValueError, match=message):
        check_adversarial_row(row)
