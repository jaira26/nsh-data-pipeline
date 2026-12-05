"""Eval fixtures: the sample warehouse and golden questions from the semantic tests, and a clean CI variable."""
from pathlib import Path

import pytest

from nsh_pipeline.config import load_params
from tests.semantic.conftest import (  # noqa: F401 - re-exported fixtures
    layer,
    processed_sample_dir,
    questions_path,
    sample_tables,
    warehouse_path,
)

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def no_ci_variable(monkeypatch):
    """CI runners set CI=true; tests that want CI behaviour set it themselves."""
    monkeypatch.delenv("CI", raising=False)


@pytest.fixture(scope="session")
def repo_params():
    return load_params(ROOT / "params.yaml")
