"""Fairness fixtures: the sample warehouse and golden questions from the semantic tests, and record builders."""
import copy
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


@pytest.fixture(scope="session")
def repo_params():
    return load_params(ROOT / "params.yaml")


@pytest.fixture
def params(repo_params):
    """A copy of params.yaml a test may change."""
    return copy.deepcopy(repo_params)


def record(qid: str, match: bool, plan_match: bool | None = None, **slices) -> dict:
    """A scored answer with its slices: record("q1", True, domain="cards") -> slices {"domain": ["cards"]}."""
    return {"id": qid, "match": match, "plan_match": match if plan_match is None else plan_match,
            "slices": {d: v if isinstance(v, list) else [v] for d, v in slices.items()}}


def records(prefix: str, n: int, correct: int, **slices) -> list[dict]:
    """n answers of one slice, the first ``correct`` of them right."""
    return [record(f"{prefix}{i:02d}", i < correct, **slices) for i in range(n)]
