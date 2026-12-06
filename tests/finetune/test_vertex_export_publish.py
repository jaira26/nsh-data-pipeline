"""Vertex AI job (Spot T4 in the fine-tuning project), T4 precision and checkpoints, Ollama export, publishing."""
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from nsh_pipeline.finetune import export, publish, train, vertex
from nsh_pipeline.finetune.dataset import build_sft
from nsh_pipeline.finetune.settings import finetune_settings

OK, FAIL = SimpleNamespace(returncode=0), SimpleNamespace(returncode=1)
REPO = finetune_settings({"finetune": {"vertex": {"project": "mlops-514419",
                                                    "staging_bucket": "gs://mlops-514419-nsh-finetune"}}})


class Runner(list):
    def __init__(self, result=OK, stdout=""):
        super().__init__()
        self.result, self.stdout = result, stdout

    def __call__(self, cmd, check=False, **kwargs):
        self.append(cmd)
        return SimpleNamespace(returncode=self.result.returncode, stdout=self.stdout)


# --- training on a T4 ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("cuda, bf16, expected", [(True, True, "bf16"), (True, False, "fp16"), (False, False, "fp32")])
def test_precision_follows_the_gpu(cuda, bf16, expected):
    assert train.choose_precision(cuda, bf16) == expected


def test_gcs_paths_use_the_vertex_mount():
    assert train.local_path("gs://b/runs/x/out") == Path("/gcs/b/runs/x/out")
    assert train.local_path("models/llm/x") == Path("models/llm/x")


def test_merge_runs_after_training(ft_params, layer, tmp_path):
    build_sft(ft_params, layer)
    merged = []

    def trainer(settings, tr, va, out, base, init):
        (out / "adapter").mkdir(parents=True)
        assert settings["train"]["save_steps"] > 0          # checkpoints on, for Spot restarts
        return {"train_loss": 1.0}
    summary = train.train(ft_params, output_dir=tmp_path / "run", trainer=trainer, log_mlflow=False, merge=True,
                          merger=lambda base, adapter, out: merged.append((base, adapter.name, out.name)),
                          sft_dir=ft_params["finetune"]["sft_dir"])
    assert merged == [("Qwen/Qwen2.5-Coder-1.5B-Instruct", "adapter", "merged")] and summary["merged"]


def test_the_default_model_is_the_small_one():
    settings = finetune_settings({})
    assert "1.5B" in settings["base_model"] and settings["vertex"]["accelerator"] == "NVIDIA_TESLA_T4"
    assert settings["vertex"]["spot"] is True and settings["export"]["method"] == "ollama"


# --- Vertex AI job ---------------------------------------------------------------------------------------------

def test_job_spec_is_a_spot_t4_running_train_with_merge():
    spec = vertex.job_spec(REPO, "train", "ft-1", quick=True, extra_args="--init-adapter x")
    pool = spec["worker_pool_specs"][0]
    assert pool["machine_spec"] == {"machine_type": "n1-standard-8", "accelerator_type": "NVIDIA_TESLA_T4",
                                    "accelerator_count": 1}
    assert spec["spot"] is True and spec["run_uri"] == "gs://mlops-514419-nsh-finetune/runs/ft-1"
    script = pool["container_spec"]["args"][0]
    assert "tar xzf /gcs/mlops-514419-nsh-finetune/runs/ft-1/code.tgz" in script
    assert "--sft-dir gs://mlops-514419-nsh-finetune/runs/ft-1/sft" in script and "--merge" in script
    assert "--no-mlflow" in script and "--quick" in script and script.endswith("--init-adapter x")
    with pytest.raises(vertex.VertexError, match="unknown command"):
        vertex.job_spec(REPO, "tune", "ft-1")


def test_project_and_bucket_rules():
    assert vertex.finetune_project(REPO, env={}) == "mlops-514419"
    assert vertex.finetune_project(REPO, env={"FINETUNE_GCP_PROJECT": "other"}) == "other"
    blank = finetune_settings({})
    assert vertex.finetune_project(blank, env={"GCP_PROJECT_ID": "p"}) == "p"
    with pytest.raises(vertex.VertexError, match="no project"):
        vertex.finetune_project(blank, env={})
    with pytest.raises(vertex.VertexError, match="staging_bucket"):
        vertex.run_uri(blank, "x")
    assert vertex.new_run_id(quick=True).startswith("quick-ft-")


def test_code_package_has_code_and_settings_only(tmp_path):
    archive = vertex.package_code(tmp_path / "code.tgz")
    names = tarfile.open(archive).getnames()
    assert "params.yaml" in names and "requirements-finetune.txt" in names
    assert "src/nsh_pipeline/finetune/train.py" in names and not any("__pycache__" in n for n in names)
    with pytest.raises(vertex.VertexError, match="repository root"):
        vertex.package_code(tmp_path / "x.tgz", root=tmp_path)


def test_upload_sends_code_and_examples(tmp_path):
    sft = tmp_path / "sft"
    sft.mkdir()
    for name in ("train.jsonl", "validation.jsonl"):
        (sft / name).write_text("{}\n")
    runner = Runner()
    commands = vertex.upload(REPO, "ft-1", sft_dir=sft, runner=runner)
    assert commands[0][-1] == "gs://mlops-514419-nsh-finetune/runs/ft-1/code.tgz"
    assert commands[1][-1].endswith("/runs/ft-1/sft/") and len(runner) == 2
    with pytest.raises(vertex.VertexError, match="upload failed"):
        vertex.upload(REPO, "ft-1", sft_dir=sft, runner=Runner(FAIL))
    with pytest.raises(vertex.VertexError, match="finetune.dataset"):
        vertex.upload(REPO, "ft-1", sft_dir=tmp_path / "none")


def test_collect_downloads_and_logs_to_mlflow(tmp_path):
    params = {"model": {"mlflow": {"tracking_uri": f"sqlite:///{tmp_path / 'mlflow.db'}"}},
              "finetune": {"output_dir": str(tmp_path / "models"),
                           "vertex": {"staging_bucket": "gs://mlops-514419-nsh-finetune"}}}

    def runner(cmd, check=False):
        dest = Path(cmd[-1])
        (dest / "run.json").write_text(json.dumps({
            "run_name": "r", "base_model": "Qwen/Qwen2.5-Coder-1.5B-Instruct", "init_adapter": None,
            "prompt_version": "p1", "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": []},
            "train": {"epochs": 2}, "data": {"train": {"examples": 3}}, "dry_run": False,
            "metrics": {"train_loss": 0.4}}))
        assert "--exclude" in cmd and cmd[-2].endswith("/runs/ft-9/out")
        return OK
    summary = vertex.collect(params, "ft-9", runner=runner)
    assert summary["mlflow_run_id"] and summary["vertex_run_id"] == "ft-9"
    assert json.loads((tmp_path / "models" / "ft-9" / "run.json").read_text())["mlflow_run_id"]
    with pytest.raises(vertex.VertexError, match="download failed"):
        vertex.collect(params, "ft-9", runner=lambda cmd, check=False: FAIL)


def test_print_shows_the_job(capsys):
    spec = vertex.main(["--print"])
    printed = json.loads(capsys.readouterr().out)
    assert printed["project"] == "mlops-514419" and spec["spot"] is True


# --- export through Ollama --------------------------------------------------------------------------------------

SHOW = """# Modelfile generated by "ollama show"
# FROM nsh-sql:latest

FROM {blob}
TEMPLATE \"\"\"{{{{ .System }}}}
{{{{ .Prompt }}}}\"\"\"
PARAMETER temperature 0
"""


def test_modelfile_from_show_keeps_the_template():
    blob, modelfile = export.modelfile_from_show(SHOW.format(blob="/x/blobs/sha256-1"))
    assert blob == "/x/blobs/sha256-1" and modelfile.startswith("FROM ./model.gguf\n")
    assert "TEMPLATE" in modelfile and modelfile.count("PARAMETER temperature") == 1 and "seed 42" in modelfile
    assert export.ollama_quant("Q4_K_M") == "q4_K_M"


def test_ollama_export_end_to_end(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    (run_dir / "merged").mkdir(parents=True)
    (run_dir / "merged" / "config.json").write_text("{}")
    (run_dir / "run.json").write_text(json.dumps({"base_model": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
                                                  "lora": {"r": 16, "alpha": 32}, "metrics": {}}))
    blob = tmp_path / "blob"
    blob.write_bytes(b"GGUF")
    monkeypatch.setattr(export.shutil, "which", lambda name: "/usr/bin/ollama")
    runner = Runner(stdout=SHOW.format(blob=blob))
    result = export.export({}, run_dir, runner=runner, merge=lambda *a: pytest.fail("already merged"))
    assert runner[0][:3] == ["ollama", "create", "nsh-sql"] and runner[0][-2:] == ["--quantize", "q4_K_M"]
    assert (run_dir / "model.gguf").read_bytes() == b"GGUF" and "TEMPLATE" in (run_dir / "Modelfile").read_text()
    assert (run_dir / "Modelfile.import").read_text().startswith("FROM ./merged")
    assert result["steps"][0]["skipped"] and (run_dir / "model_card.md").exists()
    with pytest.raises(RuntimeError, match="quantized weights"):
        export.export({}, run_dir, runner=Runner(stdout="no from line"))
    monkeypatch.setattr(export.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="not installed"):
        export.export({}, run_dir, runner=runner)


# --- publishing to the serving project's registry ----------------------------------------------------------------

def test_publish_and_fetch(tmp_path):
    params = {"finetune": {"publish": {"project": "nsh-capstone-hiral"}}}
    run_dir = tmp_path / "ft-20261207 1"
    run_dir.mkdir()
    with pytest.raises(publish.PublishError, match="finetune.export"):
        publish.publish(params, run_dir)
    for name in publish.BUNDLE:
        (run_dir / name).write_text("x")
    runner = Runner()
    out = publish.publish(params, run_dir, runner=runner)
    assert out["version"] == "ft-20261207-1" and len(runner) == len(publish.BUNDLE)
    assert runner[0][:4] == ["gcloud", "artifacts", "generic", "upload"] and "nsh-capstone-hiral" in runner[0]
    fetched = Runner()
    publish.fetch(params, "ft-1", tmp_path / "out", runner=fetched)
    assert fetched[0][3] == "download" and fetched[0][-1] == str(tmp_path / "out")
    with pytest.raises(publish.PublishError, match="upload failed"):
        publish.publish(params, run_dir, runner=Runner(FAIL))
    with pytest.raises(publish.PublishError, match="finetune.publish.project"):
        publish.fetch({"finetune": {"publish": {"project": ""}}}, "v", tmp_path)
