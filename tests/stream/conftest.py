"""Fixtures for the data-feed tests: small generated data (generator 2.0, 12 months), preprocessed once."""
import pytest

from nsh_pipeline.generate.run import generate_data
from nsh_pipeline.preprocess.run import run_preprocess
from nsh_pipeline.stream.feed import build_feed

DELAY = 30
PARAMS = {
    "seed": 42,
    "scale": "test",
    "reference_date": "2025-06-15",
    "history_months": 12,
    "scales": {"test": {"clients": 12, "max_members_per_client": 40}},
}


@pytest.fixture(scope="session")
def processed_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("feed_data")
    generate_data(PARAMS, root / "raw")
    run_preprocess(root / "raw", root / "processed", PARAMS["reference_date"])
    return root / "processed"


@pytest.fixture(scope="session")
def stream_dir(processed_dir, tmp_path_factory):
    out = tmp_path_factory.mktemp("stream")
    build_feed(processed_dir, out, label_delay_days=DELAY)
    return out


@pytest.fixture
def feed_params():
    return {"data_feed": {"out_dir": "unused", "label_delay_days": DELAY,
                          "latest_window": {"validation_days": 30, "test_days": 30, "train_months": None}}}
