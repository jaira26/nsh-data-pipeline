"""Run the fine-tuning on Vertex AI (one NVIDIA L4) in our existing GCP project.

    python -m nsh_pipeline.finetune.vertex --params params.yaml --print            # show the job, submit nothing
    python -m nsh_pipeline.finetune.vertex --params params.yaml --command tune     # submit (needs gcloud login)

The job runs this repository's code in a PyTorch GPU image: install requirements-finetune.txt, build the chat
examples, train (or tune), and write the run to $AIP_MODEL_DIR (a gs:// folder under the staging bucket).
Project from GCP_PROJECT_ID, bucket and service account from params.yaml -> finetune.vertex (never committed
secrets). google-cloud-aiplatform is imported only when submitting.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import time

from nsh_pipeline.config import load_params
from nsh_pipeline.finetune.settings import finetune_settings

COMMANDS = {"train": "python -m nsh_pipeline.finetune.train --params params.yaml",
            "tune": "python -m nsh_pipeline.finetune.tune --params params.yaml",
            "retrain": "python -m nsh_pipeline.finetune.retrain --params params.yaml --skip-data --local"}


def job_spec(settings: dict, command: str, repo_ref: str, extra_args: str = "") -> dict:
    vertex = settings["vertex"]
    script = " && ".join([
        f"git clone --depth 1 --branch {shlex.quote(repo_ref)} https://github.com/jaira26/nsh-data-pipeline.git app",
        "cd app", "pip install -q -e . -r requirements-finetune.txt",
        "dvc pull data/warehouse data/finetune evals/questions.jsonl || true",
        "python -m nsh_pipeline.finetune.dataset --params params.yaml",
        f"{COMMANDS[command]} {extra_args}".strip()])
    return {
        "display_name": f"nsh-llm-{command}-{time.strftime('%Y%m%d-%H%M%S')}",
        "worker_pool_specs": [{
            "machine_spec": {"machine_type": vertex["machine_type"], "accelerator_type": vertex["accelerator"],
                             "accelerator_count": vertex["accelerator_count"]},
            "replica_count": 1,
            "container_spec": {"image_uri": vertex["image"], "command": ["bash", "-c"], "args": [script],
                               "env": [{"name": "MLFLOW_TRACKING_URI",
                                        "value": os.environ.get("MLFLOW_TRACKING_URI", "")}]},
        }],
        "base_output_dir": f"{vertex['staging_bucket'].rstrip('/')}/finetune" if vertex["staging_bucket"] else None,
    }


def submit(spec: dict, settings: dict, project: str) -> str:  # pragma: no cover (needs GCP credentials)
    from google.cloud import aiplatform

    vertex = settings["vertex"]
    aiplatform.init(project=project, location=vertex["region"], staging_bucket=vertex["staging_bucket"] or None)
    job = aiplatform.CustomJob(display_name=spec["display_name"], worker_pool_specs=spec["worker_pool_specs"],
                               base_output_dir=spec["base_output_dir"])
    job.run(service_account=vertex["service_account"] or None, sync=False)
    return job.resource_name


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description="Fine-tune on Vertex AI")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--command", choices=sorted(COMMANDS), default="train")
    parser.add_argument("--ref", default="main", help="git branch or tag the job checks out")
    parser.add_argument("--args", default="", help="extra arguments for the command")
    parser.add_argument("--print", action="store_true", help="print the job spec, submit nothing")
    args = parser.parse_args(argv)
    settings = finetune_settings(load_params(args.params))
    spec = job_spec(settings, args.command, args.ref, args.args)
    if args.print:
        print(json.dumps(spec, indent=2))
        return spec
    project = os.environ.get("GCP_PROJECT_ID")  # pragma: no cover
    if not project:  # pragma: no cover
        raise SystemExit("set GCP_PROJECT_ID (the existing project) to submit")
    print(submit(spec, settings, project))  # pragma: no cover
    return spec  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    main()
