"""deploy/deploy_llm.sh in dry-run mode: reads params.yaml -> deploy.llm and plans a private CPU service."""
import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize("extra, expect", [
    ({}, "base model qwen2.5-coder:1.5b"),
    ({"MODEL_VERSION": "ft-1"}, "finetune.publish --params params.yaml --fetch ft-1"),
])
def test_dry_run_plans_a_private_cpu_service(extra, expect):
    env = {**os.environ, "DRY_RUN": "1", "GCP_PROJECT_ID": "demo-project", "PYTHON": sys.executable, **extra}
    out = subprocess.run(["bash", "deploy/deploy_llm.sh"], env=env, capture_output=True, text=True, check=True).stdout
    assert expect in out and "--no-allow-unauthenticated" in out and "--cpu 4 --memory 8Gi" in out
    assert "gpu" not in out.lower() and "arp-api-run@demo-project" in out and "dry run: steps 6-7 skipped" in out
