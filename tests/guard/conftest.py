"""Fixtures for the guard tests: the repo's params and semantic layer."""
from pathlib import Path

import pytest

from nsh_pipeline.config import load_params
from nsh_pipeline.guard.settings import guard_settings
from nsh_pipeline.semantic.layer import load_semantic_layer

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def repo_params():
    return load_params(ROOT / "params.yaml")


@pytest.fixture(scope="session")
def settings(repo_params):
    return guard_settings(repo_params)


@pytest.fixture(scope="session")
def layer():
    return load_semantic_layer()
