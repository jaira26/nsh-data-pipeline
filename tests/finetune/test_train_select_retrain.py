"""Training (dry run and a fake trainer), tuning, selection, export, the Vertex AI job and retraining."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from nsh_pipeline.finetune import export, retrain, select, train, tune, vertex
from nsh_pipeline.finetune.dataset import build_sft
from nsh_pipeline.finetune.settings import finetune_settings
from nsh_pipeline.nl2sql.llm import LLMError
from tests.finetune.conftest import golden_llm


@pytest.fixture
def sft_params(ft_params, layer):
    build_sft(ft_params, layer)
    return ft_params


def fake_trainer(settings, train_examples, val_examples, output_dir, base_model, init_adapter):
    (output_dir / "adapter").mkdir(parents=True, exist_ok=True)
    (output_dir / "adapter" / "adapter_config.json").write_text(json.dumps({"r": settings["lora"]["r"]}))
    return {"train_loss": 0.5, "eval_loss": 0.4 + settings["lora"]["r"] / 100}


def test_dry_run_checks_data_without_a_model(sft_params, tmp_path):
    summary = train.train(sft_params, dry_run=True, output_dir=tmp_path / "dry", log_mlflow=False)
    assert summary["metrics"] == {} and summary["data"]["train"]["examples"] > 0
    assert json.loads((tmp_path / "dry" / "run.json").read_text())["dry_run"] is True


def test_training_run_is_tracked(sft_params, tmp_path):
    summary = train.train(sft_params, output_dir=tmp_path / "run", trainer=fake_trainer, quick=True,
                          init_adapter="prod/adapter")
    assert summary["metrics"]["eval_loss"] > 0 and summary["mlflow_run_id"]
    assert summary["base_model"] == finetune_settings(sft_params)["quick_model"]
    assert (tmp_path / "run" / "adapter").exists() and summary["init_adapter"] == "prod/adapter"


def test_example_checks():
    with pytest.raises(ValueError, match="no training"):
        train.check_examples([], 100)
    with pytest.raises(ValueError, match="start with system"):
        train.check_examples([{"messages": [{"role": "user", "content": "q"}]}], 100)
    ok = {"messages": [{"role": "system", "content": "s" * 800}, {"role": "assistant", "content": "{}"}]}
    assert train.check_examples([ok], 100)["over_max_seq_len"] == 1
    with pytest.raises(FileNotFoundError, match="finetune.dataset"):
        train.read_examples("missing.jsonl")


def test_tune_picks_the_most_accurate_trial(sft_params, golden):
    def train_fn(params, settings, quick, output_dir):
        out = train.train(params, settings=settings, quick=quick, output_dir=output_dir, trainer=fake_trainer,
                          log_mlflow=False)
        return out

    def client_factory(base_model, adapter_dir):
        r = json.loads((Path(adapter_dir) / "adapter_config.json").read_text())["r"]
        return golden_llm(golden, wrong=(r == 4))          # trial 0 (r=4) answers wrong
    report = tune.tune(sft_params, train_fn=train_fn, client_factory=client_factory, limit=6)
    assert report["best"]["trial"] == 1 and report["best"]["accuracy"] == 1.0
    assert [t["accuracy"] < 1.0 for t in report["trials"]] == [True, False]
    assert Path(sft_params["finetune"]["reports_dir"], "tuning.json").exists()


def factory_for(golden):
    def client(candidate, llm_settings):
        if candidate["model"] == "down":
            from nsh_pipeline.nl2sql.llm import FakeLLM

            def fail(messages):
                raise LLMError("model not pulled")
            return FakeLLM(fail)
        return golden_llm(golden, wrong=candidate["model"] != "good")
    return client


def test_select_best_and_production_rules(ft_params, golden):
    report = select.select(ft_params, limit=6, client_factory=factory_for(golden), log_mlflow=False)
    assert report["selected"] == "good" and report["promote"] is True
    report = select.select(ft_params, limit=6, production="good", client_factory=factory_for(golden),
                           log_mlflow=False)
    assert report["promote"] is False and "production is still the best" in report["reason"]
    report = select.select(ft_params, limit=6, production="bad", client_factory=factory_for(golden))
    assert report["promote"] is True and "beats production" in report["reason"]
    down = select.select(ft_params, limit=2, candidates=[{"name": "down", "model": "down"}],
                         client_factory=factory_for(golden), log_mlflow=False)
    assert down["selected"] is None and down["candidates"][0]["error"]
    saved = json.loads(Path(ft_params["finetune"]["reports_dir"], "selection.json").read_text())
    assert saved["selected"] is None


def test_choose_respects_the_latency_budget():
    fast = {"name": "fast", "accuracy": 0.7, "latency_p95_ms": 100, "error": None}
    slow = {"name": "slow", "accuracy": 0.9, "latency_p95_ms": 9000, "error": None}
    assert select.choose([fast, slow], 1000)["name"] == "fast"
    assert select.choose([slow], 1000)["name"] == "slow"          # nothing within budget: best overall


def test_export_plan_and_run(sft_params, tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    train.train(sft_params, output_dir=run_dir, trainer=fake_trainer, log_mlflow=False)
    planned = export.export(sft_params, run_dir, dry_run=True)
    assert [s["step"] for s in planned["steps"]] == ["merge", "gguf", "quant", "files", "ollama"]
    calls = []
    monkeypatch.setattr(export.shutil, "which", lambda name: None)       # no Ollama installed
    result = export.export(sft_params, run_dir, runner=lambda cmd, check: calls.append(cmd) or
                           SimpleNamespace(returncode=0), merge=lambda *a: calls.append("merge"))
    assert calls[0] == "merge" and len(calls) == 3 and result["steps"][-1]["skipped"] == "not installed"
    assert "temperature 0" in (run_dir / "Modelfile").read_text()
    assert "QLoRA" in (run_dir / "model_card.md").read_text()
    with pytest.raises(RuntimeError, match="gguf"):
        export.export(sft_params, run_dir, runner=lambda cmd, check: SimpleNamespace(returncode=1),
                      merge=lambda *a: None)


def test_vertex_job_spec(capsys):
    settings = finetune_settings({"finetune": {"vertex": {"staging_bucket": "gs://b"}}})
    spec = vertex.job_spec(settings, "tune", "feat/x", "--quick")
    pool = spec["worker_pool_specs"][0]
    assert pool["machine_spec"]["accelerator_type"] == "NVIDIA_L4" and spec["base_output_dir"] == "gs://b/finetune"
    script = pool["container_spec"]["args"][0]
    assert "--branch feat/x" in script and script.endswith("nsh_pipeline.finetune.tune --params params.yaml --quick")
    assert vertex.main(["--print"])["display_name"].startswith("nsh-llm-train")


def test_retrain_plan_and_outcomes(ft_params, tmp_path):
    planned = retrain.retrain(ft_params, through="2025-05", dry_run=True, production="nsh-sql-ft:v1")
    steps = [s["step"] for s in planned["steps"]]
    assert steps == ["warehouse", "golden", "finetune_data", "examples", "train", "select"]
    assert "--through 2025-05" in planned["steps"][0]["cmd"] and "vertex" in planned["steps"][4]["cmd"]
    local = retrain.plan(None, local=True, init_adapter="prod", run_dir="r", production=None, skip_data=True)
    assert [s["step"] for s in local] == ["examples", "train", "export", "select"]
    assert "--init-adapter" in local[1]["cmd"]

    reports = Path(ft_params["finetune"]["reports_dir"])
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "selection.json").write_text(json.dumps({"promote": True, "selected_model": "m", "reason": "r"}))
    ok = retrain.retrain(ft_params, local=True, skip_data=True,
                         runner=lambda cmd, check: SimpleNamespace(returncode=0))
    assert ok["status"] == "ok" and ok["promote"] is True and ok["candidate"] == "m"
    failed = retrain.retrain(ft_params, runner=lambda cmd, check: SimpleNamespace(returncode=3))
    assert failed["status"] == "failed at warehouse" and len(failed["steps"]) == 1
    assert json.loads((reports / "retrain.json").read_text())["status"] == "failed at warehouse"
