"""Stage what the serving image bakes in: the registry's production model as a one-version local registry.

Run before `docker build -f Dockerfile.serve` (the deploy workflow does; so can you, locally):

    python -m nsh_pipeline.deploy.stage --out build/serve                      # registry backend from params.yaml
    REGISTRY_BACKEND=gcp GCP_PROJECT_ID=nsh-capstone-hiral python -m nsh_pipeline.deploy.stage --out build/serve

Output, copied into the image as is and served with REGISTRY_BACKEND=local:

    build/serve/registry/production.json                    the production record (version, threshold, metrics)
    build/serve/registry/versions/<version>/bundle.tar.gz   that version's bundle
    build/serve/data/warehouse/arp.duckdb                   the read-only warehouse the /ask golden engine reads
                                                            (its swipe_risk must be scored by this same model)
    build/serve/stage.json                                  what was staged, and the image tag to use

One image = one model version: rolling back a Cloud Run revision also rolls back the model. The warehouse's
`swipe_risk` scores must come from that version too (`deploy.require_current_scores`): a new denial model is only
deployed after every swipe has been re-scored with it, so /predict and the risk answers of /ask always agree.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from nsh_pipeline.config import load_params
from nsh_pipeline.registry.backends import POINTER_FILE, make_registry
from nsh_pipeline.registry.bundle import BUNDLE_NAME

STAGE_FILE = "stage.json"


class StageError(RuntimeError):
    pass


def warehouse_scores_version(path) -> str | None:
    """The model version that scored the warehouse's swipe_risk (meta.build_info -> scoring), or None."""
    import duckdb

    try:
        con = duckdb.connect(str(path), read_only=True)
    except duckdb.Error:
        return None
    try:
        rows = dict(con.execute("SELECT key, value FROM meta.build_info").fetchall())
    except duckdb.Error:
        return None
    finally:
        con.close()
    scoring = json.loads(rows.get("scoring") or "null") or {}
    return scoring.get("model_version")


def git_sha(env: dict | None = None) -> str:
    """The commit being deployed: GITHUB_SHA in CI, else `git rev-parse HEAD`, else 'nogit'."""
    env = os.environ if env is None else env
    if env.get("GITHUB_SHA"):
        return env["GITHUB_SHA"]
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "nogit"


def image_tag(version: str, sha: str) -> str:
    """<model_version>-<sha7>: a serving-code change keeps the model version, so the version alone is not unique."""
    return f"{version}-{sha[:7]}"


def stage(params: dict, out_dir, *, env: dict | None = None, registry=None) -> dict:
    """Fetch the production model into out_dir as a local registry (+ the warehouse); return the stage record."""
    env = os.environ if env is None else env
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)  # never ship a model left over from an earlier run
    registry = registry or make_registry(params["registry"], env=env)
    record = registry.get_production()
    if not record:
        raise StageError(f"The {registry.name} registry has no production model: nothing to deploy")
    version = record["version"]

    target = out / "registry" / "versions" / version
    bundle = registry.fetch(version, target)
    if bundle.name != BUNDLE_NAME:  # LocalRegistry and GcpRegistry both return <dest>/bundle.tar.gz
        bundle.rename(target / BUNDLE_NAME)
    (out / "registry" / POINTER_FILE).write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")

    warehouse = Path((params.get("warehouse") or {}).get("path", "data/warehouse/arp.duckdb"))
    engine = (params.get("api") or {}).get("engine", "golden")
    scored_by = warehouse_scores_version(warehouse) if warehouse.exists() else None
    if warehouse.exists():
        if scored_by != version and (params.get("deploy") or {}).get("require_current_scores", True):
            raise StageError(
                f"swipe_risk in {warehouse} was scored by {scored_by or 'no model'}, not the production model "
                f"{version}: re-score before deploying (python -m nsh_pipeline.scoring.run, then "
                "python -m nsh_pipeline.semantic.warehouse)")
        (out / warehouse).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(warehouse, out / warehouse)
    elif engine == "golden":
        raise StageError(f"api.engine is golden but {warehouse} is missing: run `dvc repro build_warehouse` first")

    sha = git_sha(env)
    staged = {
        "model_version": version,
        "model_name": record.get("model_name"),
        "threshold": record.get("threshold"),
        "data_version": record.get("data_version"),
        "metrics": record.get("metrics"),
        "git_sha": sha,
        "image_tag": image_tag(version, sha),
        "registry_backend": registry.name,
        "warehouse": str(warehouse) if warehouse.exists() else None,
        "swipe_risk_model_version": scored_by,
        "staged_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out / STAGE_FILE).write_text(json.dumps(staged, indent=2, default=str) + "\n", encoding="utf-8")
    return staged


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Stage the production model for the serving image.")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--out", default="build/serve")
    args = parser.parse_args(argv)
    try:
        staged = stage(load_params(args.params), args.out)
    except StageError as error:
        print(f"stage failed: {error}")
        return 1
    print(json.dumps(staged, indent=2, default=str))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
