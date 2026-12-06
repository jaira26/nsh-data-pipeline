"""Publish an exported model to the serving project's registry, and fetch it back (params.yaml -> finetune.publish).

    python -m nsh_pipeline.finetune.publish --run-dir models/llm/<run>                 # upload, version = run name
    python -m nsh_pipeline.finetune.publish --fetch <version> --out build/llm          # download (Dockerfile.llm)

The bundle is the export: model.gguf, Modelfile, model_card.md, run.json. It goes to a generic Artifact Registry
repository (Hiral's nsh-models in nsh-capstone-hiral), package finetune.publish.package, one version per run, so
the fine-tuning project (GPU) and the serving project (Cloud Run) only share this one artifact. Uploading needs
roles/artifactregistry.writer on that repository.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

from nsh_pipeline.config import load_params
from nsh_pipeline.finetune.settings import finetune_settings

BUNDLE = ("model.gguf", "Modelfile", "model_card.md", "run.json")


class PublishError(RuntimeError):
    pass


def version_for(run_dir: Path) -> str:
    """Artifact Registry versions: letters, digits, '.', '-', '_'."""
    return re.sub(r"[^A-Za-z0-9._-]", "-", Path(run_dir).name)


def _target(settings: dict) -> list[str]:
    pub = settings["publish"]
    if not pub.get("project"):
        raise PublishError("set finetune.publish.project (the serving project)")
    return ["--project", pub["project"], "--location", pub["location"], "--repository", pub["repository"],
            "--package", pub["package"]]


def publish(params: dict, run_dir, *, version: str | None = None, runner=subprocess.run) -> dict:
    settings = finetune_settings(params)
    run_dir = Path(run_dir)
    missing = [name for name in BUNDLE if not (run_dir / name).exists()]
    if missing:
        raise PublishError(f"{missing} missing in {run_dir}: run finetune.export first")
    version = version or version_for(run_dir)
    for name in BUNDLE:
        cmd = ["gcloud", "artifacts", "generic", "upload", *_target(settings), "--version", version,
               "--source", str(run_dir / name)]
        if runner(cmd, check=False).returncode != 0:
            raise PublishError(f"upload failed: {' '.join(cmd)}")
    return {"package": settings["publish"]["package"], "version": version, "files": list(BUNDLE)}


def fetch(params: dict, version: str, out_dir, *, runner=subprocess.run) -> Path:
    settings = finetune_settings(params)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["gcloud", "artifacts", "generic", "download", *_target(settings), "--version", version,
           "--destination", str(out_dir)]
    if runner(cmd, check=False).returncode != 0:
        raise PublishError(f"download failed: {' '.join(cmd)}")
    return out_dir


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description="Publish or fetch a fine-tuned model bundle")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--run-dir")
    parser.add_argument("--version", default=None)
    parser.add_argument("--fetch", metavar="VERSION")
    parser.add_argument("--out", default="build/llm")
    args = parser.parse_args(argv)
    params = load_params(args.params)
    if args.fetch:
        result = {"fetched": str(fetch(params, args.fetch, args.out))}
    elif args.run_dir:
        result = publish(params, args.run_dir, version=args.version)
    else:
        parser.error("give --run-dir (publish) or --fetch VERSION")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":  # pragma: no cover
    main()
