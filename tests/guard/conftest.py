"""Fixtures for the guard tests: params, semantic layer, mock users and a tiny in-test DuckDB."""
import copy
from pathlib import Path

import pytest

from nsh_pipeline.config import load_params
from nsh_pipeline.guard.settings import guard_settings
from nsh_pipeline.guard.tenants import UserContext, load_tenants
from nsh_pipeline.semantic.layer import load_semantic_layer
from tests.fixtures.tiny_warehouse import build_tiny_warehouse

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def repo_params():
    return load_params(ROOT / "params.yaml")


@pytest.fixture(scope="session")
def settings(repo_params):
    return guard_settings(repo_params)


@pytest.fixture
def loose_settings(settings):
    """Settings with small-cell suppression off (min_cell_size 1), for tests about other behaviour."""
    out = copy.deepcopy(settings)
    out["min_cell_size"] = 1
    return out


@pytest.fixture(scope="session")
def layer():
    return load_semantic_layer()


@pytest.fixture(scope="session")
def tenants(settings):
    return load_tenants(settings)


@pytest.fixture(scope="session")
def internal(tenants):
    return tenants["internal.analyst@example.com"]


@pytest.fixture(scope="session")
def broker(tenants):
    return tenants["broker.north@example.com"]           # clients 001, 002


@pytest.fixture(scope="session")
def client_user(tenants):
    return tenants["client.one@example.com"]             # client 001


@pytest.fixture(scope="session")
def outsider():
    return UserContext("nobody@example.com", "admin")


@pytest.fixture(scope="session")
def con(layer):
    connection = build_tiny_warehouse(layer)
    yield connection
    connection.close()
