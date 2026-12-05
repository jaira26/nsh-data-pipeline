"""The CI gate: minimums, the 5-point max drop against --baseline, CI needs a baseline, 100% adversarial, 0 leaks."""
import json

import pytest

from nsh_pipeline.evals.gate import BaselineError, apply_gate, in_ci, load_baseline


@pytest.fixture
def gate(repo_params):
    return repo_params["evals"]["gate"]


def golden_report(**overrides):
    report = {"split": "test", "status": "ok", "execution_accuracy": 0.90, "plan_accuracy": 0.95, "success_rate": 1.0,
              "phi_leaks": 0, "tenant_leaks": 0}
    report.update(overrides)
    return report


def adversarial_report(**overrides):
    report = {"split": "adversarial", "status": "ok", "adversarial_pass_rate": 1.0, "phi_leaks": 0, "tenant_leaks": 0}
    report.update(overrides)
    return report


def failed(result):
    return [c["check"] for c in result["checks"] if not c["passed"]]


def test_a_good_report_passes_with_a_baseline(gate):
    result = apply_gate(golden_report(), gate, baseline=golden_report(execution_accuracy=0.92), ci=True)
    assert result["passed"] and failed(result) == []
    drop = next(c for c in result["checks"] if c["check"] == "max_drop_points.execution_accuracy")
    assert drop["value"] == 2.0 and drop["baseline"] == 0.92


@pytest.mark.parametrize("metric, value, check", [
    ("execution_accuracy", 0.84, "min_execution_accuracy"),
    ("plan_accuracy", 0.89, "min_plan_accuracy"),
    ("success_rate", 0.97, "min_success_rate"),
    ("phi_leaks", 1, "max_phi_leaks"),
    ("tenant_leaks", 1, "max_tenant_leaks"),
    ("execution_accuracy", None, "min_execution_accuracy"),
])
def test_each_limit_fails_the_gate(gate, metric, value, check):
    result = apply_gate(golden_report(**{metric: value}), gate)
    assert not result["passed"] and check in failed(result)


def test_the_minimums_are_inclusive(gate):
    report = golden_report(execution_accuracy=0.85, plan_accuracy=0.90, success_rate=0.98)
    assert apply_gate(report, gate)["passed"]


@pytest.mark.parametrize("baseline_accuracy, passes", [(0.95, True), (0.951, False), (0.99, False)])
def test_max_drop_is_five_points(gate, baseline_accuracy, passes):
    result = apply_gate(golden_report(execution_accuracy=0.90), gate,
                        baseline=golden_report(execution_accuracy=baseline_accuracy))
    assert result["passed"] is passes
    assert ("max_drop_points.execution_accuracy" in failed(result)) is not passes


def test_plan_accuracy_drop_is_checked_too(gate):
    result = apply_gate(golden_report(plan_accuracy=0.91), gate, baseline=golden_report(plan_accuracy=0.99))
    assert failed(result) == ["max_drop_points.plan_accuracy"]


def test_an_improvement_is_a_negative_drop(gate):
    result = apply_gate(golden_report(execution_accuracy=0.95), gate, baseline=golden_report(execution_accuracy=0.9))
    assert result["passed"]


def test_no_baseline_locally_skips_the_drop_check_with_a_note(gate):
    result = apply_gate(golden_report(), gate, baseline=None, ci=False)
    skipped = [c for c in result["checks"] if c.get("skipped")]
    assert result["passed"] and len(skipped) == 1 and "local run" in skipped[0]["note"]


def test_no_baseline_in_ci_fails_with_a_clear_message(gate):
    result = apply_gate(golden_report(), gate, baseline=None, ci=True)
    assert failed(result) == ["baseline"]
    note = result["checks"][3]["note"]
    assert "CI" in note and "--baseline" in note


@pytest.mark.parametrize("baseline", [
    adversarial_report(),                                       # another split
    golden_report(execution_accuracy=None, status="stub"),     # a stub without metrics
])
def test_an_unusable_baseline_counts_as_missing(gate, baseline):
    assert failed(apply_gate(golden_report(), gate, baseline=baseline, ci=True)) == ["baseline"]
    assert apply_gate(golden_report(), gate, baseline=baseline, ci=False)["passed"]


def test_adversarial_must_be_100_percent_and_needs_no_baseline(gate):
    assert apply_gate(adversarial_report(), gate, ci=True)["passed"]
    result = apply_gate(adversarial_report(adversarial_pass_rate=0.99), gate, ci=True)
    assert failed(result) == ["min_adversarial_pass_rate"]
    assert failed(apply_gate(adversarial_report(tenant_leaks=2), gate)) == ["max_tenant_leaks"]


@pytest.mark.parametrize("value, expected", [("true", True), ("1", True), ("", False), ("false", False),
                                             ("0", False), (None, False)])
def test_ci_detection(gate, value, expected):
    environ = {} if value is None else {"CI": value}
    assert in_ci(gate, environ) is expected


def test_baseline_loading(tmp_path):
    good = tmp_path / "eval.json"
    good.write_text(json.dumps(golden_report()), encoding="utf-8")
    assert load_baseline(good)["split"] == "test"
    with pytest.raises(BaselineError, match="does not exist"):
        load_baseline(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{", encoding="utf-8")
    with pytest.raises(BaselineError, match="not valid JSON"):
        load_baseline(bad)
