"""End to end: the fairness stage on the sample warehouse with the offline fake LLM."""
import json

import pytest

from nsh_pipeline.evals import run as evals_run
from nsh_pipeline.evals.models import FakeLLM
from nsh_pipeline.fairness import run as fairness_run
from nsh_pipeline.fairness.slices import DIMENSIONS
from nsh_pipeline.guard.settings import guard_settings
from nsh_pipeline.semantic.golden import load_questions
from nsh_pipeline.semantic.warehouse import connect

CONTRACT = {"accuracy", "gaps", "flagged_slices", "passed"}   # task assigner 4.4 / docs/api.md


@pytest.fixture
def run(questions_path, warehouse_path, layer, tmp_path):  # noqa: F811
    def _run(params, **kwargs):
        kwargs.setdefault("out_dir", tmp_path / "fairness")
        return fairness_run.run_fairness(params, questions_path=questions_path, warehouse_path=warehouse_path,
                                         layer=layer, **kwargs)
    return _run


@pytest.fixture
def cli(questions_path, warehouse_path, tmp_path):  # noqa: F811
    def _cli(*args):
        return fairness_run.main(["--questions", str(questions_path), "--warehouse", str(warehouse_path),
                                  "--out-dir", str(tmp_path / "fairness"), *args])
    return _cli


def test_the_perfect_fake_passes_with_every_dimension(params, run, tmp_path):
    report = run(params)
    assert CONTRACT <= set(report) and report["passed"] and report["status"] == "ok"
    assert report["model"] == "fake" and report["splits"] == ["test"] and report["n_questions"] > 30
    assert set(report["accuracy"]) == set(DIMENSIONS)
    assert set(report["accuracy"]["role"]) == {"internal", "broker", "client"}
    assert all(row["execution_accuracy"] == 1.0 for d in DIMENSIONS for row in report["accuracy"][d].values())
    assert report["largest_gap"] is None and report["flagged_slices"] == []
    assert report["mitigation"]["requests"] == [] and report["planted"] is None
    assert any("offline stand-in" in note for note in report["notes"])

    out = tmp_path / "fairness"
    assert json.loads((out / "fairness.json").read_text()) == json.loads(json.dumps(report, default=str))
    assert "Fairness gate passed" in (out / "fairness.md").read_text()
    answers = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    assert len(answers) == report["n_answers"] and {"slices", "role", "split", "match"} <= set(answers[0])


def test_roles_answer_the_same_questions(params, run):
    report = run(params)
    compared = report["roles"]["questions_compared"]
    assert {row["n"] for row in report["accuracy"]["role"].values()} == {compared}
    assert report["n_answers"] == report["n_questions"] + 2 * compared
    assert report["roles"]["asked_as"] == {"internal.analyst@example.com": "internal",
                                           "broker.north@example.com": "broker", "client.one@example.com": "client"}
    assert compared + len(report["roles"]["excluded"]) == report["n_questions"]


def test_a_planted_weak_slice_is_flagged_with_a_pair_request(params, run):
    report = run(params, plant="phrasing=long")
    assert not report["passed"] and report["planted"]["slice"] == "long"
    assert [(f["dimension"], f["slice"]) for f in report["flagged_slices"]] == [("phrasing", "long")]
    assert report["accuracy"]["phrasing"]["long"]["execution_accuracy"] == 0.0
    request = report["mitigation"]["requests"][0]
    planted = len(report["planted"]["question_ids"])
    assert request["priority"] == "required" and request["extra_pairs"] == 20 * planted
    assert set(request["example_question_ids"]) <= set(report["planted"]["question_ids"])
    assert len(request["example_question_ids"]) == params["llm_fairness"]["mitigation"]["max_examples"]
    assert report["largest_gap"]["dimension"] == "phrasing" and report["largest_gap"]["gap_pts"] == 100.0


def test_results_from_the_eval_runner_give_the_same_report(params, run, questions_path, warehouse_path, layer,
                                                           tmp_path):
    evals_run.run_eval(params, "test", out_dir=tmp_path / "evals", questions_path=questions_path,
                       warehouse_path=warehouse_path, layer=layer)
    asked = run(params, out_dir=tmp_path / "asked")
    reused = run(params, out_dir=tmp_path / "reused", results=[tmp_path / "evals" / "test" / "results.jsonl"])
    assert reused["accuracy"] == asked["accuracy"] and reused["n_answers"] == asked["n_answers"]


def test_results_need_every_question_and_the_same_model(params, run, tmp_path):
    results = tmp_path / "evals" / "test" / "results.jsonl"
    results.parent.mkdir(parents=True)
    results.write_text(json.dumps({"id": "q001", "user": "internal.analyst@example.com", "match": True}) + "\n")
    with pytest.raises(fairness_run.FairnessSetupError, match="no answer for"):
        run(params, results=[results])
    (results.parent / "eval.json").write_text(json.dumps({"model": "golden"}))
    with pytest.raises(fairness_run.FairnessSetupError, match="scored with model 'golden'"):
        run(params, results=[results])
    with pytest.raises(fairness_run.FairnessSetupError, match="not found"):
        run(params, results=[tmp_path / "missing.jsonl"])


def test_without_role_users_only_internal_is_measured(params, run):
    params["llm_fairness"]["role_users"] = []
    report = run(params)
    assert set(report["accuracy"]["role"]) == {"internal"}
    assert report["accuracy"]["role"]["internal"]["status"] == "too_small"
    assert any("not measured" in note for note in report["notes"])


def test_answers_from_two_models_are_refused(params, run, questions_path, warehouse_path, layer):  # noqa: F811
    class DigestPerRole(FakeLLM):
        def ask(self, question, user, *, history=None):
            answer = super().ask(question, user, history=history)
            answer.model_digest = f"digest-{user.role}"
            return answer

    con = connect(warehouse_path)
    try:
        engine = DigestPerRole(layer, con, guard_settings(params), golden=load_questions(questions_path, "test"))
        with pytest.raises(fairness_run.FairnessSetupError, match="different models"):
            run(params, con=con, engine=engine)
    finally:
        con.close()


@pytest.mark.parametrize("change, message", [
    (lambda p: p["llm_fairness"].update(role_users=["nobody@example.com"]), "not in api.users"),
    (lambda p: p["llm_fairness"]["segment_columns"].update(tier="vip_tier"), "not in the semantic layer"),
])
def test_bad_settings_stop_the_run(params, run, change, message):
    change(params)
    with pytest.raises((fairness_run.FairnessSetupError, ValueError), match=message):
        run(params)


def test_plant_needs_an_offline_model_and_a_real_slice(params, run, tmp_path):
    with pytest.raises(fairness_run.FairnessSetupError, match="offline model"):
        run(params, model="nl2sql", plant="phrasing=long")
    with pytest.raises(fairness_run.FairnessSetupError, match="no question"):
        run(params, plant="domain=astrology")
    with pytest.raises(fairness_run.FairnessSetupError, match="DIMENSION=SLICE"):
        fairness_run.parse_plant("role=client")
    assert fairness_run.parse_plant(None) is None


def test_missing_section_or_files(params, run, tmp_path):
    with pytest.raises(ValueError, match="llm_fairness"):
        fairness_run.fairness_settings({})
    with pytest.raises(fairness_run.FairnessSetupError, match="dvc repro golden"):
        fairness_run.load_split_questions(tmp_path / "none.jsonl", ["test"])
    with pytest.raises(fairness_run.FairnessSetupError, match="no questions"):
        run(params, splits=["nosuchsplit"])


# ---- CLI ----------------------------------------------------------------------------------------------------------
def test_cli_exit_codes(cli, tmp_path):
    assert cli() == 0
    assert cli("--plant", "domain=claims") == 1
    assert cli("--plant", "domain=claims", "--no-fail") == 0
    assert cli("--plant", "nonsense") == 2
    assert cli("--warehouse", str(tmp_path / "missing.duckdb")) == 2
    report = json.loads((tmp_path / "fairness" / "fairness.json").read_text())
    assert report["flagged_slices"][0]["slice"] == "claims"
