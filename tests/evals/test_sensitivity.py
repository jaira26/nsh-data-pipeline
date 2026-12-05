"""LLM sensitivity report from MLflow runs, and graceful degradation when there are none."""
import copy
import json

import pytest

from nsh_pipeline.evals import run as evals_run
from nsh_pipeline.evals import sensitivity


@pytest.fixture
def store_params(repo_params, tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    params = copy.deepcopy(repo_params)
    params["evals"]["sensitivity"]["tracking_uri"] = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    params["evals"]["sensitivity"]["out_dir"] = str(tmp_path / "report")
    import mlflow
    previous = mlflow.get_tracking_uri()
    yield params
    mlflow.set_tracking_uri(previous)                      # log_eval_run sets the global URI; do not leak it


def report_for(accuracy, split="validation"):
    return {"split": split, "model": "nl2sql", "execution_accuracy": accuracy, "plan_accuracy": accuracy + 0.05,
            "valid_sql_rate": 0.98, "latency_p95": 900.0, "phi_leaks": 0, "status": "ok"}


def test_no_store_gives_a_no_runs_report(store_params, tmp_path):
    report = sensitivity.build_report(store_params)
    assert report["status"] == "no_runs" and "no MLflow store" in report["message"] and report["factors"] == {}
    assert "No sensitivity runs yet" in (tmp_path / "report" / "sensitivity.md").read_text(encoding="utf-8")
    assert json.loads((tmp_path / "report" / "sensitivity.json").read_text(encoding="utf-8"))["n_runs"] == 0


def test_cli_exits_0_without_runs(store_params, tmp_path):
    import yaml
    path = tmp_path / "params.yaml"
    path.write_text(yaml.safe_dump(store_params), encoding="utf-8")
    assert sensitivity.main(["--params", str(path)]) == 0


def test_runs_are_grouped_by_each_factor(store_params, tmp_path):
    grid = [("0.0", "2", "p2", "8", 0.80), ("0.0", "4", "p3", "16", 0.88), ("0.7", "2", "p3", "8", 0.74),
            ("0.7", "4", "p2", "16", 0.78), ("0.2", "4", "p3", "16", 0.86)]
    for temperature, k, prompt, rank, accuracy in grid:
        sensitivity.log_eval_run(report_for(accuracy), {"temperature": temperature, "few_shot_k": k,
                                                        "prompt_version": prompt, "lora_rank": rank}, store_params)
    report = sensitivity.build_report(store_params)
    assert report["status"] == "ok" and report["n_runs"] == 5
    temperature = report["factors"]["temperature"]
    assert list(temperature["levels"]) == ["0.0", "0.2", "0.7"]                  # numeric order
    assert temperature["levels"]["0.0"] == {"n": 2, "execution_accuracy": 0.84, "plan_accuracy": 0.89,
                                            "valid_sql_rate": 0.98, "latency_p95": 900.0}
    assert temperature["spread"] == pytest.approx(0.86 - 0.76) and temperature["best_level"] == "0.2"
    assert report["factors"]["few_shot_k"]["best_level"] == "4"
    assert set(report["ranking"]) == {"temperature", "few_shot_k", "prompt_version", "lora_rank"}
    spreads = [report["factors"][f]["spread"] for f in report["ranking"]]
    assert spreads == sorted(spreads, reverse=True)
    assert "| temperature |" in (tmp_path / "report" / "sensitivity.md").read_text(encoding="utf-8")


def test_a_single_level_is_noted_and_other_stages_ignored(store_params):
    sensitivity.log_eval_run(report_for(0.8), {"temperature": "0.0"}, store_params)
    import mlflow
    with mlflow.start_run():
        mlflow.set_tags({"stage": "training", "temperature": "0.9"})
        mlflow.log_metric("execution_accuracy", 0.1)
    report = sensitivity.build_report(store_params)
    assert report["n_runs"] == 1
    assert report["factors"]["temperature"]["spread"] is None and report["factors"]["temperature"]["note"]
    assert report["factors"]["lora_rank"]["runs"] == 0 and report["ranking"] == []


def test_missing_experiment_is_reported(store_params):
    sensitivity.log_eval_run(report_for(0.8), {"temperature": "0.0"}, store_params)
    other = copy.deepcopy(store_params)
    other["evals"]["sensitivity"]["experiment"] = "nobody-logged-here"
    report = sensitivity.build_report(other)
    assert report["status"] == "no_runs" and "not found" in report["message"]


def test_eval_cli_logs_to_mlflow(store_params, questions_path, warehouse_path, tmp_path):
    import yaml
    path = tmp_path / "params.yaml"
    path.write_text(yaml.safe_dump(store_params), encoding="utf-8")
    code = evals_run.main(["--split", "validation", "--params", str(path), "--questions", str(questions_path),
                           "--warehouse", str(warehouse_path), "--out-dir", str(tmp_path / "evals"),
                           "--log-mlflow", "--tag", "temperature=0.0", "--tag", "prompt_version=fake-p0"])
    assert code == 0
    report = sensitivity.build_report(store_params)
    assert report["n_runs"] == 1 and report["factors"]["prompt_version"]["levels"]["fake-p0"]["n"] == 1
    assert evals_run.main(["--split", "validation", "--params", str(path), "--tag", "oops"]) == 2
