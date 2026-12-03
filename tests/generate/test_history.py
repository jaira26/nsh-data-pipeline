"""Generator 2.0 (history_months): multi-year window, as-of cap, clientType, commissions, determinism."""
from datetime import date

import pytest

from nsh_pipeline.generate.clients import CLIENT_TYPES
from nsh_pipeline.generate.common import active_months, month_starts, window_start
from nsh_pipeline.generate.run import build_collections, generate_data, generator_version
from nsh_pipeline.preprocess.run import run_preprocess
from nsh_pipeline.validation.schemas.processed import PROCESSED_SCHEMAS
from tests.generate.conftest import make_test_params

REFERENCE = date(2025, 6, 15)
HISTORY = 36


def v2_params(seed=42) -> dict:
    return {**make_test_params(seed), "history_months": HISTORY}


@pytest.fixture(scope="module")
def v2_world():
    return build_collections(v2_params())[0]


def _day(value: str) -> date:
    return date.fromisoformat(value[:10])


def test_window_start():
    assert window_start(REFERENCE) == date(2025, 1, 1)  # legacy: plan year
    assert window_start(REFERENCE, 36) == date(2022, 7, 1)
    assert window_start(REFERENCE, 1) == date(2025, 6, 1)


def test_month_starts_and_active_months():
    months = month_starts(date(2022, 7, 1), REFERENCE)
    assert len(months) == HISTORY and months[0] == date(2022, 7, 1) and months[-1] == date(2025, 6, 1)
    assert active_months(date(2025, 1, 1), date(2025, 7, 1)) == pytest.approx(182 / 30.44)  # both ends inclusive


def test_generator_version():
    assert generator_version(make_test_params()) == "1.1"
    assert generator_version(v2_params()) == "2.0"


def test_swipes_cover_36_months_and_stop_at_as_of(v2_world):
    days = [_day(s["date_of_service"]) for s in v2_world["wex_claims"]]
    assert min(days) >= date(2022, 7, 1) and max(days) <= REFERENCE
    assert len({(d.year, d.month) for d in days}) >= 30


def test_no_claim_is_created_or_closed_after_as_of(v2_world):
    for claim in v2_world["claims"]:
        assert _day(claim["createdAt"]) <= REFERENCE
        if claim["closedAt"]:
            assert _day(claim["closedAt"]) <= REFERENCE


def test_bills_span_the_window(v2_world):
    months = {(r["year"], r["month"]) for r in v2_world["reserves"]}
    assert (2022, 7) in months and (2025, 6) in months and len(months) == HISTORY


def test_every_client_has_a_client_type(v2_world):
    types = [app["employer"].get("clientType") for app in v2_world["applications"]]
    assert set(types) <= set(CLIENT_TYPES) and None not in types


def test_commissions_link_to_bills_and_balance(v2_world):
    bills = {b["_id"] for b in v2_world["bills"]}
    rows = v2_world["commissions"]
    assert rows and all(r["bill"] in bills for r in rows)
    assert {r["direction"] for r in rows} == {"AR", "AP"}
    assert any(r["isAdjustment"] for r in rows)  # retro adjustments exist (and may be negative)
    assert all(r["amount"] >= 0 for r in rows if not r["isAdjustment"])


def test_legacy_params_have_no_v2_fields():
    world = build_collections(make_test_params())[0]
    assert "commissions" not in world
    assert all("clientType" not in app["employer"] for app in world["applications"])


def test_same_seed_gives_identical_v2_files(tmp_path):
    first = generate_data(v2_params(), tmp_path / "a")
    second = generate_data(v2_params(), tmp_path / "b")
    assert first["files"] == second["files"]
    assert first["history_months"] == HISTORY and "commissions.jsonl" in first["files"]


def test_v2_data_preprocesses_and_passes_schemas(tmp_path):
    import pandas as pd

    generate_data(v2_params(), tmp_path / "raw")
    counts = run_preprocess(tmp_path / "raw", tmp_path / "processed", "2025-06-15")
    assert counts["commissions"] > 0
    for name in counts:
        PROCESSED_SCHEMAS[name].validate(pd.read_parquet(tmp_path / "processed" / f"{name}.parquet"))
