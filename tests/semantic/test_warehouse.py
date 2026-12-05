from datetime import date

import duckdb
import pytest

from nsh_pipeline.constants import EXCLUDED_ORG_IDS
from nsh_pipeline.semantic.warehouse import (
    DROPPED_COLUMNS,
    GOVERNED_VIEWS,
    build_info,
    build_warehouse,
    connect,
)


def main_objects(con):
    return {r[0] for r in con.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'").fetchall()}


def test_only_governed_views_in_main(warehouse_path):
    con = connect(warehouse_path)
    assert main_objects(con) == set(GOVERNED_VIEWS)
    kinds = {r[0] for r in con.execute(
        "SELECT table_type FROM information_schema.tables WHERE table_schema = 'main'").fetchall()}
    assert kinds == {"VIEW"}


def test_connection_is_read_only(warehouse_path):
    con = connect(warehouse_path)
    with pytest.raises(duckdb.Error):
        con.execute("CREATE TABLE hack (x INTEGER)")
    with pytest.raises(duckdb.Error):
        con.execute("DELETE FROM base.swipes")


def test_missing_warehouse_has_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="dvc repro build_warehouse"):
        connect(tmp_path / "nope.duckdb")


def test_excluded_organisations_are_removed(warehouse_path):
    con = connect(warehouse_path)
    assert con.execute("SELECT COUNT(*) FROM base.clients WHERE is_excluded_org").fetchone()[0] == 2
    for view in GOVERNED_VIEWS:
        cols = [r[0] for r in con.execute(f"DESCRIBE {view}").fetchall()]
        if "client_id" in cols:
            ids = {r[0] for r in con.execute(f"SELECT DISTINCT client_id FROM {view}").fetchall()}
            assert not ids & EXCLUDED_ORG_IDS, view


def test_direct_identifiers_never_reach_the_warehouse(warehouse_path):
    con = connect(warehouse_path)
    every_column = {r[0] for r in con.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_schema IN ('main', 'base')").fetchall()}
    banned = {c for cols in DROPPED_COLUMNS.values() for c in cols}
    assert not every_column & banned


def test_dates_are_plain_dates(warehouse_path):
    con = connect(warehouse_path)
    types = dict((r[0], r[1]) for r in con.execute("DESCRIBE swipes_view").fetchall())
    assert types["service_date"] == "DATE"
    assert types["service_month"] == "DATE"


def test_build_info_is_stored(warehouse_path):
    info = build_info(connect(warehouse_path))
    assert info["as_of_date"] == "2025-06-15"
    assert info["governed_views"] == list(GOVERNED_VIEWS)
    assert info["row_counts"]["clients_view"] == 3


def test_through_cuts_rows_and_reopens_later_closes(processed_sample_dir, tmp_path):
    path = tmp_path / "arp.duckdb"
    info = build_warehouse(processed_sample_dir, path, reference_date=date(2025, 6, 15), through="2025-02")
    con = connect(path)
    assert info["as_of_date"] == "2025-02-28"
    assert con.execute("SELECT MAX(service_date) FROM swipes_view").fetchone()[0] <= date(2025, 2, 28)
    # the claim closed on 2025-04-10 was still open at the end of February
    assert con.execute("SELECT COUNT(*) FROM claims_view WHERE NOT is_open").fetchone()[0] == 0


def test_full_build_keeps_the_april_close(warehouse_path):
    con = connect(warehouse_path)
    assert con.execute("SELECT COUNT(*) FROM claims_view WHERE NOT is_open").fetchone()[0] == 1


def test_rebuild_replaces_the_file(processed_sample_dir, tmp_path):
    path = tmp_path / "arp.duckdb"
    build_warehouse(processed_sample_dir, path, reference_date=date(2025, 6, 15), through="2025-02")
    build_warehouse(processed_sample_dir, path, reference_date=date(2025, 6, 15))
    assert build_info(connect(path))["through"] is None
    assert not (tmp_path / "arp.duckdb.tmp").exists()


def test_claims_aging_uses_the_as_of_date(warehouse_path):
    con = connect(warehouse_path)
    rows = con.execute("SELECT aging_bucket, open_claims, as_of_date FROM claims_aging").fetchall()
    assert rows == [("90+", 1, date(2025, 6, 15))]  # the February claim is still open in June


def test_swipe_risk_has_every_scored_swipe_with_its_threshold(warehouse_path, scoring_path):
    import pandas as pd

    con = connect(warehouse_path)
    scores = pd.read_parquet(scoring_path)
    view = con.execute("SELECT swipe_id, denial_probability, predicted_denied, threshold, model_version, client_id "
                       "FROM swipe_risk ORDER BY swipe_id").df()
    active = {r[0] for r in con.execute("SELECT client_id FROM clients_view").fetchall()}
    assert set(view["client_id"]) <= active
    merged = view.merge(scores, on="swipe_id")
    assert len(merged) == len(view) > 0
    assert (merged["denial_probability"] == merged["risk_score"]).all()
    assert (merged["predicted_denied"] == merged["risk_flag"]).all()
    assert set(view["threshold"]) == {0.5} and set(view["model_version"]) == {"test-v1"}
    assert build_info(con)["scoring"]["model_version"] == "test-v1"


def test_swipe_risk_never_shows_a_member(warehouse_path):
    con = connect(warehouse_path)
    columns = {r[0] for r in con.execute("DESCRIBE swipe_risk").fetchall()}
    assert not columns & {"member_id", "nswid", "first_name", "last_name"}


def test_swipe_risk_is_empty_without_scores(processed_sample_dir, tmp_path):
    path = tmp_path / "arp.duckdb"
    info = build_warehouse(processed_sample_dir, path, reference_date=date(2025, 6, 15),
                           scoring_path=tmp_path / "missing.parquet")
    con = connect(path)
    assert con.execute("SELECT COUNT(*) FROM swipe_risk").fetchone()[0] == 0
    assert info["scoring"] is None and info["row_counts"]["swipe_risk"] == 0


def test_swipe_risk_follows_the_through_cut(processed_sample_dir, scoring_path, tmp_path):
    path = tmp_path / "arp.duckdb"
    build_warehouse(processed_sample_dir, path, reference_date=date(2025, 6, 15), through="2025-02",
                    scoring_path=scoring_path)
    latest = connect(path).execute("SELECT MAX(service_date) FROM swipe_risk").fetchone()[0]
    assert latest is None or latest <= date(2025, 2, 28)
