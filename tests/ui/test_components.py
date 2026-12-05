"""App building blocks without a browser: charts per result shape, exports, the API client, HTML pieces."""
import io

import openpyxl
import pytest
from fastapi.testclient import TestClient

from nsh_pipeline.api.app import DEFAULTS, create_app
from nsh_pipeline.api.engine import FakeEngine
from nsh_pipeline.ui import theme
from nsh_pipeline.ui.charts import SERIES, build_chart, probability_histogram
from nsh_pipeline.ui.client import IAP_HEADER, ApiClient, ApiError
from nsh_pipeline.ui.export import to_csv, to_excel


def spec(chart, columns, rows):
    return build_chart(chart, columns, rows).to_dict()


def test_bar_chart_is_ranked_single_colour_with_a_leader_label():
    d = spec({"type": "bar", "x": "category", "y": ["denial_rate"]}, ["category", "denial_rate"],
             [["Medical", 0.08], ["Dental", 0.17], ["Vision", 0.14]])
    bars, leader = d["layer"]
    assert bars["mark"]["color"] == SERIES[0] and bars["mark"]["cornerRadiusEnd"] == 4
    assert bars["encoding"]["y"]["sort"] == ["Dental", "Vision", "Medical"]
    assert bars["encoding"]["x"]["axis"]["format"] == ".0%"                     # rates on a percent axis
    assert leader["mark"]["type"] == "text" and "tooltip" in bars["encoding"]


def test_grouped_bar_and_line_use_the_fixed_palette_and_a_legend_only_for_several_series():
    grouped = spec({"type": "grouped_bar", "x": "state", "y": ["denial_rate", "approval_rate"]},
                   ["state", "denial_rate", "approval_rate"], [["CA", 0.1, 0.8], ["OR", 0.2, 0.7]])
    assert grouped["encoding"]["color"]["scale"]["range"] == SERIES[:2]
    single = spec({"type": "line", "x": "month", "y": ["swipes"]}, ["month", "swipes"],
                  [["2025-01-01", 10], ["2025-02-01", 12]])
    line, points, rule = single["layer"]
    assert line["mark"]["strokeWidth"] == 2 and points["mark"]["size"] == 64
    assert line["encoding"]["x"]["type"] == "temporal" and line["encoding"]["color"]["legend"] is None
    params = single.get("params", []) + rule.get("params", [])  # Altair may hoist the selection to the top
    assert any(p.get("select", {}).get("nearest") for p in params)   # crosshair on hover
    double = spec({"type": "line", "x": "month", "y": ["premium_usd", "claims_usd"]},
                  ["month", "premium_usd", "claims_usd"], [["2025-01", 1.0, 2.0], ["2025-02", 2.0, 3.0]])
    assert double["layer"][0]["encoding"]["color"]["legend"] == {}
    assert double["layer"][0]["encoding"]["y"]["axis"]["format"] == "$,.0f"


@pytest.mark.parametrize("kind", ["metric", "table", "none"])
def test_no_chart_for_metric_table_or_none(kind):
    assert build_chart({"type": kind}, ["a"], [[1]]) is None


def test_probability_histogram_marks_the_threshold():
    d = probability_histogram([0.1, 0.6, 0.7], 0.5).to_dict()
    assert d["layer"][1]["mark"]["type"] == "rule"


def test_exports_keep_the_result_and_its_provenance():
    answer = {"question": "Denials?", "summary": "s", "sql": "SELECT 1", "row_count": 1, "data_version": "data-v2.0",
              "model": "m", "prompt_version": "p", "request_id": "r", "columns": ["c", "v"], "rows": [["a", 1]]}
    assert to_csv(["c", "v"], [["a", 1]]) == b"c,v\r\na,1\r\n"
    book = openpyxl.load_workbook(io.BytesIO(to_excel(answer)))
    assert book.sheetnames == ["Result", "About"]
    assert [c.value for c in book["Result"][2]] == ["a", 1]
    about = {row[0].value: row[1].value for row in book["About"].iter_rows(min_row=2)}
    assert about["SQL"] == "SELECT 1" and about["Data version"] == "data-v2.0"


def test_client_calls_the_api_and_forwards_the_signed_in_user(tmp_path):
    settings = {**DEFAULTS, "trust_iap_header": True, "reports_file": str(tmp_path / "r.json"),
                "feedback_file": str(tmp_path / "f.jsonl")}
    session = TestClient(create_app(settings, FakeEngine()))
    signed_in = ApiClient(session=session, identity="accounts.google.com:analyst@example.com")
    assert signed_in.headers == {IAP_HEADER: "accounts.google.com:analyst@example.com"}
    assert signed_in.whoami()["role"] == "internal" and signed_in.health()["engine"] == "fake"
    answer = signed_in.ask("Denial rate by service category?")
    assert signed_in.feedback(answer["request_id"], "up")["status"] == "recorded"
    report = signed_in.save_report("Denials", answer["question"], answer["sql"], answer["chart"])
    assert signed_in.run_report(report["id"])["status"] == "ok" and len(signed_in.reports()) == 1
    assert signed_in.schedule_report(report["id"], {"frequency": "daily"})["schedule"]["frequency"] == "daily"
    assert signed_in.delete_report(report["id"]) is None and signed_in.templates() == []
    with pytest.raises(ApiError) as error:
        ApiClient(session=session).whoami()                       # no IAP header: not signed in
    assert error.value.status_code == 401 and error.value.detail == "Not signed in"
    with pytest.raises(ApiError, match="503"):
        signed_in.predict_schema()


def test_html_pieces_escape_text_and_show_provenance():
    assert "&lt;b&gt;" in theme.headline("<b>")
    strip = theme.provenance({"sql": "SELECT 1", "data_version": "data-v2.0", "model": "m", "prompt_version": "p3",
                              "row_count": 1234, "status": "ok", "latency_ms": 41.2, "cached": True,
                              "request_id": "abcdef123456"})
    assert "SQL on governed views" in strip and "data-v2.0" in strip and "1,234 rows" in strip
    assert "cached" in strip and "abcdef12" in strip
    assert 'class="nsh-badge refused"' in theme.question_line("q", "refused")
    assert "From cache" in theme.question_line("q", "ok", cached=True)
    assert theme.kpis([("Rate", "9.3%")], "Jan 2025").count("nsh-kpi\"") == 1
    meter = theme.meter(1.4, 0.53, "#000")
    assert "width:100.0%" in meter and "threshold 53%" in meter
