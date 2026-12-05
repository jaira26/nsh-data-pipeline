"""The guard changes nothing about a correct answer: every golden SQL, run through guard.execute on the sample
warehouse, returns exactly the golden expected result (internal user, small-cell suppression off)."""
import json

import pytest

from nsh_pipeline.guard.execute import execute
from nsh_pipeline.semantic.warehouse import connect
from tests.semantic.conftest import processed_sample_dir, questions_path, sample_tables, warehouse_path  # noqa: F401


@pytest.fixture(scope="module")
def golden(questions_path):  # noqa: F811
    return [json.loads(line) for line in questions_path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture(scope="module")
def sample_con(warehouse_path):  # noqa: F811
    con = connect(warehouse_path)
    yield con
    con.close()


def _canon(rows, order_matters):
    rows = [[json.dumps(v, sort_keys=True, default=str) for v in row] for row in rows]
    return rows if order_matters else sorted(rows)


def test_guarded_golden_results_equal_the_expected(golden, sample_con, internal, layer, loose_settings):
    mismatches = []
    for q in golden:
        result = execute(q["golden_sql"], internal, layer, sample_con, settings=loose_settings)
        expected = q["expected"]
        if result.status != "ok":
            mismatches.append((q["id"], result.status, result.reasons))
            continue
        order = bool(q["tolerance"].get("order_matters"))
        if result.columns != expected["columns"] or _canon(result.rows, order) != _canon(expected["rows"], order):
            mismatches.append((q["id"], "different result"))
    assert len(golden) >= 150
    assert mismatches == []


def test_broker_golden_results_only_hold_their_clients(golden, sample_con, broker, layer, loose_settings):
    for q in golden:
        result = execute(q["golden_sql"], broker, layer, sample_con, settings=loose_settings)
        assert result.status in ("ok", "failed") and "RESULT-TENANT-001" not in result.rule_ids, q["id"]
        assert result.status == "ok", (q["id"], result.error)
