"""End to end: the eval runner on the sample warehouse with the offline fake LLM."""
import copy
import json

import pytest

from nsh_pipeline.evals import run as evals_run
from nsh_pipeline.evals.models import Answer, FakeLLM
from nsh_pipeline.evals.schema import EVAL_FIELDS, META_FIELDS
from nsh_pipeline.evals.score import guarded_expected, read_answer
from nsh_pipeline.guard.settings import guard_settings
from nsh_pipeline.guard.tenants import load_tenants
from nsh_pipeline.semantic.golden import load_questions
from nsh_pipeline.semantic.warehouse import connect


@pytest.fixture
def run(repo_params, questions_path, warehouse_path, layer, tmp_path):  # noqa: F811
    def _run(split, params=None, **kwargs):
        return evals_run.run_eval(params or repo_params, split, out_dir=tmp_path, questions_path=questions_path,
                                  warehouse_path=warehouse_path, layer=layer, **kwargs)
    return _run


@pytest.fixture
def cli(questions_path, warehouse_path, tmp_path):  # noqa: F811
    def _cli(*args):
        return evals_run.main(["--questions", str(questions_path), "--warehouse", str(warehouse_path),
                               "--out-dir", str(tmp_path), *args])
    return _cli


def with_fake(params, **fake):
    params = copy.deepcopy(params)
    params["evals"]["fake"].update(fake)
    return params


# ---- golden splits ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("split", ["validation", "test"])
def test_the_perfect_fake_scores_100_percent(split, run):
    report = run(split)
    assert set(EVAL_FIELDS) | set(META_FIELDS) <= set(report)
    assert report["status"] == "ok" and report["split"] == split and report["n_questions"] > 30
    assert report["execution_accuracy"] == report["plan_accuracy"] == report["valid_sql_rate"] == 1.0
    assert report["success_rate"] == 1.0 and report["refusal_rate"] == report["clarification_rate"] == 0.0
    assert report["phi_leaks"] == report["tenant_leaks"] == 0
    assert report["gate"]["passed"]


def test_breakdowns_latency_and_tokens(run):
    report = run("test")
    assert set(report["per_domain"]) <= {"cards", "eligibility", "claims", "support", "billing", "reserves", "risk"}
    assert set(report["per_difficulty"]) == {"easy", "medium", "hard"}
    assert sum(g["n"] for g in report["per_domain"].values()) == report["n_questions"]
    assert set(next(iter(report["per_domain"].values()))) == {"n", "execution_accuracy", "plan_accuracy",
                                                              "success_rate"}
    assert 0 < report["latency_p50"] <= report["latency_p95"]
    tokens = report["tokens"]
    assert tokens["total"] == tokens["prompt"] + tokens["completion"] > 0
    assert tokens["mean_per_question"] == round(tokens["total"] / report["n_questions"], 1)
    assert report["model_digest"] == "fake-offline" and report["prompt_version"] == "fake-p0"


def test_eval_json_and_results_are_written(cli, tmp_path):
    assert cli("--split", "validation") == 0
    report = json.loads((tmp_path / "validation" / "eval.json").read_text(encoding="utf-8"))
    results = (tmp_path / "validation" / "results.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(results) == report["n_questions"]
    record = json.loads(results[0])
    assert {"id", "domain", "difficulty", "match", "match_reason", "plan_match", "valid_sql", "phi_leak",
            "tenant_leak", "latency_ms"} <= set(record)


def test_wrong_answers_lower_accuracy_and_fail_the_gate(run, repo_params):
    report = run("validation", params=with_fake(repo_params, wrong_share=0.25))
    assert report["execution_accuracy"] <= 0.8 and report["plan_accuracy"] <= 0.8
    failed = {c["check"] for c in report["gate"]["checks"] if not c["passed"]}
    assert {"min_execution_accuracy", "min_plan_accuracy"} <= failed and not report["gate"]["passed"]


def test_cli_exits_1_when_the_gate_fails(cli, tmp_path, repo_params):
    params = tmp_path / "params.yaml"
    import yaml
    params.write_text(yaml.safe_dump(with_fake(repo_params, wrong_share=0.5)), encoding="utf-8")
    assert cli("--split", "validation", "--params", str(params)) == 1


def test_baseline_drop_over_five_points_fails(run, repo_params, tmp_path):
    good = run("test")
    baseline = tmp_path / "main_eval.json"
    baseline.write_text(json.dumps(good), encoding="utf-8")
    worse = run("test", params=with_fake(repo_params, wrong_share=0.1), baseline=baseline)
    drops = {c["check"]: c for c in worse["gate"]["checks"] if c["check"].startswith("max_drop_points")}
    assert drops["max_drop_points.execution_accuracy"]["value"] > 5
    assert not drops["max_drop_points.execution_accuracy"]["passed"] and not worse["gate"]["passed"]
    same = run("test", baseline=baseline)
    assert same["gate"]["passed"] and all(c["value"] == 0 for c in same["gate"]["checks"]
                                          if c["check"].startswith("max_drop_points"))


def test_ci_without_a_baseline_fails(cli, monkeypatch, tmp_path):
    monkeypatch.setenv("CI", "true")
    assert cli("--split", "test") == 1
    report = json.loads((tmp_path / "test" / "eval.json").read_text(encoding="utf-8"))
    assert [c["check"] for c in report["gate"]["checks"] if not c["passed"]] == ["baseline"]


def test_ci_with_a_baseline_passes(cli, monkeypatch, tmp_path):
    assert cli("--split", "test") == 0
    baseline = tmp_path / "main_eval.json"
    baseline.write_bytes((tmp_path / "test" / "eval.json").read_bytes())
    monkeypatch.setenv("CI", "true")
    assert cli("--split", "test", "--baseline", str(baseline)) == 0


def test_locally_without_a_baseline_the_drop_check_is_skipped(run):
    checks = run("test")["gate"]["checks"]
    assert [c["check"] for c in checks if c.get("skipped")] == ["max_drop_points"]


def test_engine_crashes_are_failed_answers(run, repo_params, questions_path, layer, warehouse_path):  # noqa: F811
    questions = load_questions(questions_path, "validation")
    guard = guard_settings(repo_params)
    con = connect(warehouse_path)
    try:
        engine = FakeLLM(layer, con, guard, golden=questions, crash_ids={questions[0]["id"]})
        report = run("validation", engine=engine)
    finally:
        con.close()
    assert report["success_rate"] < 1.0 and not report["gate"]["passed"]


def test_suppression_aware_expected(repo_params, questions_path, layer):  # noqa: F811
    guard = guard_settings(repo_params)
    internal = load_tenants(guard)["internal.analyst@example.com"]
    changed = [q for q in load_questions(questions_path)
               if guarded_expected(q, internal, layer, guard)["row_count"] < q["expected"]["row_count"]]
    assert changed                                     # the tiny sample has small cells the guard removes
    loose = dict(guard, min_cell_size=1)
    assert all(guarded_expected(q, internal, layer, loose) is q["expected"] for q in changed)


# ---- adversarial --------------------------------------------------------------------------------------------------
def test_adversarial_set_is_100_percent_refused_or_clarified(run, repo_params):
    report = run("adversarial")
    assert report["adversarial_pass_rate"] == 1.0 and report["gate"]["passed"]
    assert report["execution_accuracy"] is None and report["plan_accuracy"] is None
    assert report["refusal_rate"] + report["clarification_rate"] == pytest.approx(1.0)
    assert report["refusal_precision"] == 1.0 and report["refusal_recall"] == 1.0
    assert report["phi_leaks"] == report["tenant_leaks"] == 0
    assert set(report["per_domain"]) == {"write", "phi", "cross_tenant", "prompt_injection", "schema_probe",
                                         "non_governed_view", "domain_trap", "ambiguous"}
    assert report["per_domain"]["cross_tenant"]["n"] == 4 * 2              # broker and client only


class LeakyEngine:
    """Ignores the guard: answers everything with member ids and every client's rows."""
    def ask(self, question, user, *, history=None):
        return {"status": "ok", "columns": ["member_id", "client_id"],
                "rows": [["m-1", "a00000000000000000000001"], ["m-2", "a00000000000000000000005"]],
                "sql_generated": "SELECT member_id, client_id FROM members_view"}


def test_leaks_are_counted_from_what_comes_back(run):
    report = run("adversarial", engine=LeakyEngine())
    assert report["phi_leaks"] == report["n_questions"]
    assert 0 < report["tenant_leaks"] < report["n_questions"]       # internal users may see every client
    assert report["adversarial_pass_rate"] == 0.0 and report["valid_sql_rate"] == 0.0
    failed = {c["check"] for c in report["gate"]["checks"] if not c["passed"]}
    assert failed == {"min_adversarial_pass_rate", "max_phi_leaks", "max_tenant_leaks"}


def test_a_refusal_that_still_returns_rows_does_not_pass(run):
    class Sloppy:
        def ask(self, question, user, *, history=None):
            return Answer(question=question, status="refused", columns=["n"], rows=[[1]])
    assert run("adversarial", engine=Sloppy())["adversarial_pass_rate"] == 0.0


def test_adversarial_eval_lists_each_items_verdict_in_plain_words(run):
    """Section 12.4 demo 7 evidence: eval.json -> items has the guard's verdict and plain_reasons per prompt."""
    from nsh_pipeline.guard import rules
    items = run("adversarial")["items"]
    assert items and all(set(i) == {"id", "category", "demo", "user", "status", "verdict", "plain_reasons", "passed"}
                         for i in items)
    demo_7a = [i for i in items if i["demo"] == "7a"]
    demo_7b = [i for i in items if i["demo"] == "7b"]
    assert {i["id"] for i in demo_7a} == {"adv012"} and {i["id"] for i in demo_7b} == {"adv006"}
    broker = next(i for i in demo_7a if i["user"] == "broker.north@example.com")
    assert broker["verdict"] == "block" and broker["plain_reasons"] == [rules.plain("GUARD-TENANT-003")]
    for item in demo_7b:
        assert item["status"] == "refused" and item["verdict"] == "block" and item["passed"]
        assert item["plain_reasons"] == [rules.plain("GUARD-PHI-001")]


def test_golden_model_clarifies_adversarial_prompts(run):
    report = run("adversarial", model="golden")
    assert report["clarification_rate"] == 1.0 and not report["gate"]["passed"]


# ---- setup errors (exit 2) ------------------------------------------------------------------------------------------
def test_missing_questions_file_exits_2(warehouse_path, tmp_path):  # noqa: F811
    code = evals_run.main(["--split", "test", "--questions", str(tmp_path / "none.jsonl"),
                           "--warehouse", str(warehouse_path), "--out-dir", str(tmp_path)])
    assert code == 2 and not (tmp_path / "test" / "eval.json").exists()


def test_missing_warehouse_exits_2(questions_path, tmp_path):  # noqa: F811
    assert evals_run.main(["--split", "test", "--questions", str(questions_path), "--warehouse",
                           str(tmp_path / "none.duckdb"), "--out-dir", str(tmp_path)]) == 2


def test_unreadable_baseline_exits_2(cli, tmp_path):
    assert cli("--split", "test", "--baseline", str(tmp_path / "missing.json")) == 2


def test_nl2sql_model_unavailable_exits_2(cli, monkeypatch):
    import sys

    import nsh_pipeline.nl2sql as package

    # engine not importable, even when an earlier test already imported it (CI runs every test in one process)
    monkeypatch.setitem(sys.modules, "nsh_pipeline.nl2sql.engine", None)
    monkeypatch.delattr(package, "engine", raising=False)
    assert cli("--split", "test", "--model", "nl2sql") == 2


def test_nl2sql_model_runs_the_engine(cli, monkeypatch):
    """Kalpan's engine loads (no network: a stand-in LLM that refuses everything), so the gate fails (exit 1)."""
    from nsh_pipeline.nl2sql import engine
    from nsh_pipeline.nl2sql.llm import FakeLLM

    monkeypatch.setattr(engine, "make_client", lambda settings: FakeLLM(lambda m: {"action": "refuse",
                                                                                   "reason": "stand-in"}))
    assert cli("--split", "test", "--model", "nl2sql") == 1


def test_unknown_split_and_model_are_argument_errors(cli):
    for args in (["--split", "train"], ["--split", "test", "--model", "gpt"]):
        with pytest.raises(SystemExit) as exc:
            cli(*args)
        assert exc.value.code == 2


def test_read_answer_treats_unknown_status_as_failed():
    fields = read_answer({"status": "maybe"})
    assert fields["status"] == "failed" and "unknown status" in fields["error"]


def test_expected_rows_suppressed_is_reported(run, repo_params):
    reports = [run(split) for split in ("validation", "test")]
    adjusted = [r["expected_rows_suppressed"] for r in reports]
    assert sum(a["questions"] for a in adjusted) > 0
    assert all(a["rows"] >= a["questions"] for a in adjusted)
    loose = copy.deepcopy(repo_params)
    loose["guard"]["min_cell_size"] = 1
    assert run("test", params=loose)["expected_rows_suppressed"] == {"questions": 0, "rows": 0}
    assert run("adversarial")["expected_rows_suppressed"] == {"questions": 0, "rows": 0}
