"""Run the fine-tuning on Vertex AI in the project that has a GPU (params.yaml -> finetune.vertex).

    python -m nsh_pipeline.finetune.vertex --print                  # show the job, upload and submit nothing
    python -m nsh_pipeline.finetune.vertex                          # upload data + code, submit (needs gcloud login)
    python -m nsh_pipeline.finetune.vertex --collect <run id>       # download the result, log it to MLflow

Each run lives in <staging_bucket>/runs/<run id>/:
    code.tgz   a snapshot of this checkout (src/, params.yaml, requirements-finetune.txt): no git push needed
    sft/       the chat examples from data/finetune_sft (finetune.dataset), so the job needs no DVC credentials
    out/       what the job writes through Vertex AI's /gcs/ mount: adapter/, merged/, checkpoints/, run.json

The job: one Spot NVIDIA T4 on n1-standard-8 (finetune.vertex), Vertex AI's PyTorch GPU training image, the
fine-tuning libraries from requirements-finetune.txt, then `finetune.train --merge`. A Spot machine can be
stopped; the job is restarted and training resumes from its last checkpoint. MLflow runs on the laptop, so the
job trains with --no-mlflow and --collect logs the run afterwards. Project: FINETUNE_GCP_PROJECT, else
finetune.vertex.project, else GCP_PROJECT_ID. google-cloud-aiplatform is imported only when submitting.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import shlex
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

from nsh_pipeline.config import load_params
from nsh_pipeline.finetune.settings import finetune_settings

COMMANDS = ("train", "retrain")   # retrain: what the monitor-and-retrain workflow submits (same job, fresh data)
CODE_PATHS = ("src", "params.yaml", "requirements-finetune.txt")


class VertexError(RuntimeError):
    pass


def finetune_project(settings: dict, env=None) -> str:
    env = os.environ if env is None else env
    project = env.get("FINETUNE_GCP_PROJECT") or settings["vertex"].get("project") or env.get("GCP_PROJECT_ID")
    if not project:
        raise VertexError("no project: set finetune.vertex.project or FINETUNE_GCP_PROJECT")
    return project


def run_uri(settings: dict, run_id: str) -> str:
    bucket = (settings["vertex"].get("staging_bucket") or "").rstrip("/")
    if not bucket.startswith("gs://"):
        raise VertexError("set finetune.vertex.staging_bucket to a gs:// bucket in the fine-tuning project")
    return f"{bucket}/runs/{run_id}"


def new_run_id(quick: bool = False) -> str:
    return f"{'quick-' if quick else ''}ft-{time.strftime('%Y%m%d-%H%M%S')}"


def package_code(out_path, root=".") -> Path:
    """code.tgz with the code and settings the job needs (no data, no models, no git history)."""
    out_path, root = Path(out_path), Path(root)
    with tarfile.open(out_path, "w:gz") as tar:
        for name in CODE_PATHS:
            if not (root / name).exists():
                raise VertexError(f"{root / name} not found: run from the repository root")
            tar.add(root / name, arcname=name,
                    filter=lambda info: None if "__pycache__" in info.name or info.name.endswith(".pyc") else info)
    return out_path


def job_script(settings: dict, run_id: str, quick: bool = False, extra_args: str = "") -> str:
    uri = run_uri(settings, run_id)
    mount = "/gcs/" + uri[len("gs://"):]
    train = (f"PYTHONPATH=src python -m nsh_pipeline.finetune.train --params params.yaml --sft-dir {uri}/sft "
             f"--output-dir {uri}/out --no-mlflow --merge {'--quick ' if quick else ''}{extra_args}").strip()
    return " && ".join([
        "set -e", "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True", "mkdir -p /tmp/app",
        f"tar xzf {shlex.quote(mount + '/code.tgz')} -C /tmp/app", "cd /tmp/app",
        "pip install -q pyyaml -r requirements-finetune.txt", "nvidia-smi || true", train])


def job_spec(settings: dict, command: str, run_id: str, *, quick: bool = False, extra_args: str = "") -> dict:
    if command not in COMMANDS:
        raise VertexError(f"unknown command {command!r}; expected one of {COMMANDS}")
    vertex = settings["vertex"]
    return {
        "display_name": f"nsh-llm-{command}-{run_id}",
        "run_id": run_id,
        "run_uri": run_uri(settings, run_id),
        "spot": bool(vertex.get("spot")),
        "worker_pool_specs": [{
            "machine_spec": {"machine_type": vertex["machine_type"], "accelerator_type": vertex["accelerator"],
                             "accelerator_count": vertex["accelerator_count"]},
            "replica_count": 1,
            "container_spec": {"image_uri": vertex["image"], "command": ["bash", "-c"],
                               "args": [job_script(settings, run_id, quick, extra_args)]},
        }],
    }


def upload(settings: dict, run_id: str, *, sft_dir=None, root=".", runner=subprocess.run) -> list[list[str]]:
    """Copy code.tgz and the chat examples to <run>/; returns the commands run."""
    sft = Path(sft_dir or settings["sft_dir"])
    files = [sft / "train.jsonl", sft / "validation.jsonl"]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise VertexError(f"{missing} not found: run `python -m nsh_pipeline.finetune.dataset` first")
    uri = run_uri(settings, run_id)
    commands = []
    with tempfile.TemporaryDirectory() as tmp:
        code = package_code(Path(tmp) / "code.tgz", root)
        commands.append(["gcloud", "storage", "cp", str(code), f"{uri}/code.tgz"])
        commands.append(["gcloud", "storage", "cp", *map(str, files), f"{uri}/sft/"])
        for cmd in commands:
            if runner(cmd, check=False).returncode != 0:
                raise VertexError(f"upload failed: {' '.join(cmd)}")
    return commands


def submit(spec: dict, settings: dict, project: str) -> str:  # pragma: no cover (needs GCP credentials)
    from google.cloud import aiplatform

    vertex = settings["vertex"]
    aiplatform.init(project=project, location=vertex["region"], staging_bucket=vertex["staging_bucket"])
    job = aiplatform.CustomJob(display_name=spec["display_name"], worker_pool_specs=spec["worker_pool_specs"],
                               base_output_dir=spec["run_uri"])
    options = {"service_account": vertex.get("service_account") or None, "restart_job_on_worker_restart": True}
    if spec["spot"]:
        from google.cloud.aiplatform.compat.types import custom_job as custom_job_types
        options["scheduling_strategy"] = custom_job_types.Scheduling.Strategy.SPOT
    accepted = set(inspect.signature(job.submit).parameters)
    job.submit(**{k: v for k, v in options.items() if k in accepted})
    return job.resource_name


def collect(params: dict, run_id: str, *, dest=None, runner=subprocess.run, log_mlflow: bool = True) -> dict:
    """Download <run>/out (without checkpoints) to models/llm/<run id> and log the run to MLflow."""
    settings = finetune_settings(params)
    dest = Path(dest or Path(settings["output_dir"]) / run_id)
    dest.mkdir(parents=True, exist_ok=True)
    cmd = ["gcloud", "storage", "rsync", "--recursive", "--exclude", r"checkpoints/.*",
           f"{run_uri(settings, run_id)}/out", str(dest)]
    if runner(cmd, check=False).returncode != 0:
        raise VertexError(f"download failed: {' '.join(cmd)} (has the job finished?)")
    summary = json.loads((dest / "run.json").read_text(encoding="utf-8"))
    summary["output_dir"], summary["vertex_run_id"] = str(dest), run_id
    if log_mlflow and not summary.get("mlflow_run_id"):
        from nsh_pipeline.finetune.train import log_run
        summary["mlflow_run_id"] = log_run(summary, settings, dest)
    (dest / "run.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    return summary


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description="Fine-tune on Vertex AI (Spot T4)")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--command", choices=COMMANDS, default="train")
    parser.add_argument("--quick", action="store_true", help="the small quick_model and a slice of the data")
    parser.add_argument("--args", default="", help="extra arguments for finetune.train")
    parser.add_argument("--print", action="store_true", help="print the job spec; upload and submit nothing")
    parser.add_argument("--collect", metavar="RUN_ID", help="download a finished run and log it to MLflow")
    args = parser.parse_args(argv)
    params = load_params(args.params)
    if args.collect:
        summary = collect(params, args.collect)
        print(json.dumps({k: summary.get(k) for k in ("output_dir", "base_model", "metrics", "mlflow_run_id")},
                         indent=2, default=str))
        return summary
    settings = finetune_settings(params)
    run_id = new_run_id(args.quick)
    spec = job_spec(settings, args.command, run_id, quick=args.quick, extra_args=args.args)
    if args.print:
        print(json.dumps({"project": finetune_project(settings), **spec}, indent=2))
        return spec
    project = finetune_project(settings)  # pragma: no cover (needs GCP credentials)
    upload(settings, run_id)  # pragma: no cover
    name = submit(spec, settings, project)  # pragma: no cover
    print(json.dumps({"run_id": run_id, "job": name, "project": project, "console":  # pragma: no cover
                      f"https://console.cloud.google.com/vertex-ai/training/custom-jobs?project={project}",
                      "collect": f"python -m nsh_pipeline.finetune.vertex --collect {run_id}"}, indent=2))
    return spec  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    main()
