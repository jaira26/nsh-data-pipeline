"""Fixtures for the ARP data-layer tests: a warehouse built from the hand-made sample dataset."""
from datetime import date

import pandas as pd
import pytest

from nsh_pipeline.preprocess.run import build_tables, load_raw
from nsh_pipeline.semantic.golden import build_golden
from nsh_pipeline.semantic.layer import load_semantic_layer
from nsh_pipeline.semantic.warehouse import build_warehouse

AS_OF = "2025-06-15"
REFERENCE_DATE = date(2025, 6, 15)


@pytest.fixture(scope="session")
def layer():
    return load_semantic_layer()


@pytest.fixture(scope="session")
def sample_tables(sample_raw_dir):
    return build_tables(load_raw(sample_raw_dir), AS_OF)


def write_processed(tables: dict, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
    return out_dir


@pytest.fixture(scope="session")
def processed_sample_dir(sample_tables, tmp_path_factory):
    """The sample tables plus a claim closed in April, written like data/processed/."""
    tables = {name: df.copy() for name, df in sample_tables.items()}
    claims = tables["claims"]
    claims.loc[0, "closed_at"] = pd.Timestamp("2025-04-10", tz="UTC")
    return write_processed(tables, tmp_path_factory.mktemp("processed"))


@pytest.fixture(scope="session")
def warehouse_path(processed_sample_dir, tmp_path_factory):
    path = tmp_path_factory.mktemp("warehouse") / "arp.duckdb"
    build_warehouse(processed_sample_dir, path, reference_date=REFERENCE_DATE)
    return path


@pytest.fixture(scope="session")
def questions_path(warehouse_path, layer, tmp_path_factory):
    """evals/questions.jsonl built from the real golden_source.yaml on the sample warehouse."""
    out = tmp_path_factory.mktemp("evals") / "questions.jsonl"
    build_golden("evals/golden_source.yaml", warehouse_path, out, layer)
    return out
