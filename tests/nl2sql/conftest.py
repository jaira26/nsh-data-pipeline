"""Fixtures for the text-to-SQL engine: the sample warehouse (shared with tests/semantic) and a fake LLM."""
import duckdb
import pytest

from tests.semantic.conftest import layer, processed_sample_dir, questions_path, sample_tables, warehouse_path  # noqa: F401

DENIAL_SQL = ("SELECT service_category, AVG(CASE WHEN status = 'Denied' THEN 1.0 ELSE 0.0 END) AS denial_rate "
              "FROM swipes_view GROUP BY service_category ORDER BY denial_rate DESC")


def sql_reply(sql: str, views=("swipes_view",)) -> dict:
    return {"action": "sql", "views": list(views), "sql": sql}


@pytest.fixture(scope="session")
def client_ids(warehouse_path):  # noqa: F811 (the imported fixture)
    con = duckdb.connect(str(warehouse_path), read_only=True)
    try:
        return [r[0] for r in con.execute(
            "SELECT client_id FROM swipes_view GROUP BY client_id ORDER BY COUNT(*) DESC").fetchall()]
    finally:
        con.close()
