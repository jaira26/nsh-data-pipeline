"""Monitoring fixtures: a small generated warehouse (12 months, ~100 swipes a month) with its golden questions."""
from datetime import date
from pathlib import Path

import pytest

from nsh_pipeline.config import load_params
from nsh_pipeline.generate.run import generate_data
from nsh_pipeline.preprocess.run import run_preprocess
from nsh_pipeline.semantic.golden import build_golden
from nsh_pipeline.semantic.layer import load_semantic_layer
from nsh_pipeline.semantic.warehouse import build_warehouse

ROOT = Path(__file__).resolve().parents[2]
GENERATED = {"seed": 42, "scale": "test", "reference_date": "2025-06-15", "history_months": 12,
             "scales": {"test": {"clients": 12, "max_members_per_client": 40}}}
PERIOD = "2025-05"


@pytest.fixture(scope="session")
def repo_params():
    return load_params(ROOT / "params.yaml")


@pytest.fixture(scope="session")
def layer():
    return load_semantic_layer()


@pytest.fixture(scope="session")
def monitoring_data(tmp_path_factory, layer):
    root = tmp_path_factory.mktemp("monitoring_data")
    generate_data(GENERATED, root / "raw")
    run_preprocess(root / "raw", root / "processed", GENERATED["reference_date"])
    build_warehouse(root / "processed", root / "arp.duckdb", reference_date=date(2025, 6, 15))
    build_golden(ROOT / "evals" / "golden_source.yaml", root / "arp.duckdb", root / "questions.jsonl", layer)
    return {"warehouse": root / "arp.duckdb", "questions": root / "questions.jsonl"}


@pytest.fixture(autouse=True)
def no_ci_variable(monkeypatch):
    monkeypatch.delenv("CI", raising=False)
