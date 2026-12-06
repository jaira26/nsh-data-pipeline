"""Fixtures for the ARP data-layer tests: a warehouse built from the hand-made sample dataset."""
import hashlib
import json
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


SCORE_THRESHOLD = 0.5
SCORE_VERSION = "test-v1"


def write_fake_scores(processed_dir, out_dir, threshold=SCORE_THRESHOLD, version=SCORE_VERSION):
    """swipe_risk.parquet + .json like scoring.run writes: deterministic scores, denied swipes score higher."""
    swipes = pd.read_parquet(processed_dir / "swipes.parquet")
    noise = swipes["swipe_id"].map(lambda s: int(hashlib.sha256(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF)
    score = (0.1 + 0.5 * (swipes["status"] == "Denied") + 0.4 * noise).clip(0, 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"swipe_id": swipes["swipe_id"].astype(str), "risk_score": score, "risk_flag": score >= threshold,
                  "model_version": version, "scored_at": pd.Timestamp("2025-06-16", tz="UTC")}
                 ).to_parquet(out_dir / "swipe_risk.parquet", index=False)
    (out_dir / "swipe_risk.json").write_text(json.dumps({"threshold": threshold, "model_version": version}),
                                             encoding="utf-8")
    return out_dir / "swipe_risk.parquet"


@pytest.fixture(scope="session")
def warehouse_path(processed_sample_dir, tmp_path_factory):
    """Sample warehouse with fake denial scores (self-contained: other test packages import this fixture alone)."""
    root = tmp_path_factory.mktemp("warehouse")
    scores = write_fake_scores(processed_sample_dir, root / "scoring")
    build_warehouse(processed_sample_dir, root / "arp.duckdb", reference_date=REFERENCE_DATE, scoring_path=scores)
    return root / "arp.duckdb"


@pytest.fixture(scope="session")
def scoring_path(warehouse_path):
    return warehouse_path.parent / "scoring" / "swipe_risk.parquet"


@pytest.fixture(scope="session")
def questions_path(warehouse_path, layer, tmp_path_factory):
    """evals/questions.jsonl built from the real golden_source.yaml on the sample warehouse."""
    out = tmp_path_factory.mktemp("evals") / "questions.jsonl"
    build_golden("evals/golden_source.yaml", warehouse_path, out, layer)
    return out
