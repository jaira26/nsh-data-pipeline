"""App building blocks without a browser: the widget kit, report composition, theme pieces, exports, the client."""
import io

import openpyxl
import pytest
from fastapi.testclient import TestClient

from nsh_pipeline.api.app import DEFAULTS, create_app
from nsh_pipeline.api.engine import FakeEngine
from nsh_pipeline.ui import theme
from nsh_pipeline.ui import widgets as w
from nsh_pipeline.ui.client import DEV_USER_HEADER, IAP_HEADER, ApiClient, ApiError
from nsh_pipeline.ui.compose import cap, compact, compose, label, narrative, polarity, title_of
from nsh_pipeline.ui.export import to_csv, to_excel

from tests.api.test_app import USERS


def answer(columns, rows, chart=None, **extra):
    return {"status": "ok", "columns": columns, "rows": rows, "row_count": len(rows),
            "chart": chart or {"type": "bar", "x": columns[0], "y": columns[1:]}, **extra}


RATES = answer(["service_category", "denial_rate"], [["Medical", 0.079], ["Dental", 0.173], ["Vision", 0.15],
                                                     ["Drugs & Medicine", 0.067]])


# --- the widget kit ----------------------------------------------------------------------------------

def test_ranked_bars_scale_to_the_top_value_and_mark_the_mean():
    html = w.hbars([("Dental", 0.2, "20%"), ("Vision", 0.1, "10%")], 0.2, title="Rate", ref=0.15, ref_label="mean 15%")
    assert "width:100.0%" in html and "width:50.0%" in html
    assert 'class="avgline"' in html and "mean 15%" in html and "*0.750)" in html
    assert "--vv:54px" in html                                           # short values keep the concept's column
    assert "--vv:83px" in w.hbars([("A", 3.1e5, "$312,275.29")], 3.2e5, title="t")  # long money values widen it


def test_diverging_bars_split_around_the_mean_with_the_polarity_colours():
    html = w.dbars([("Hot", 0.2, "20%"), ("Cool", 0.1, "10%")], 0.15, "mean 15%", title="vs mean",
                   below=("below", "var(--div-cool)"), above=("above", "var(--div-hot)"))
    assert "left:50%;width:50.0%;background:var(--div-hot)" in html
    assert "right:50%;width:50.0%;background:var(--div-cool)" in html
    assert html.index("dmidtag") < html.index('class="dbar"')            # the mean's tag sits above the rows


def test_donut_line_scatter_histogram_and_grid_are_inline_svg_or_html():
    donut = w.donut([("A", 3, "3"), ("B", 1, "1")], title="Share", total_text="4")
    assert donut.count("<path") == 2 and "75%" in donut and "25%" in donut
    assert "<circle" in w.donut([("All", 1, "1")], title="Share")          # a full circle is not an arc
    line = w.line(["Jan", "Feb", "Mar"], [("rate", [0.1, None, 0.2], ["10%", "—", "20%"])], title="Trend",
                  axis_text=lambda v: f"{v:.0%}")
    assert line.startswith('<div class="ct">Trend</div>') and "<polyline" in line and "<svg" in line
    scatter = w.scatter([("A", 1, 2, "A: 1, 2"), ("B", 2, 4, "B: 2, 4")], title="s", xlab="x", ylab="y",
                        ref_line=True, ref_text="equal")
    assert scatter.count("<circle") == 2 and "equal" in scatter
    hist = w.histogram([0.05, 0.5, 0.95], 0.5, title="h")
    assert "var(--critical)" in hist and "likely denied" in hist
    grid = w.grid(["Name", "Rate"], [["<b>x</b>", "1%"]], note="1 row", numeric=[False, True])
    assert "&lt;b&gt;" in grid and "text-align:right" in grid
    assert 'data-sortable="1"' in grid and 'data-num="1"' in grid and 'class="sortbtn"' in grid
    keyed = w.grid(["Month", "Paid"], [["Jan 2025", "$1.2M"], ["Feb 2025", "—"]], raw=[["2025-01-01", 1.2e6],
                                                                                     [None, None]])
    assert 'data-v="2025-01-01"' in keyed and 'data-v="1200000.0"' in keyed and keyed.count("data-v=") == 2


def test_widgets_escape_names():
    assert "<script>" not in w.hbars([("<script>", 1, "1")], 1, title="<t>")
    assert "&lt;t&gt;" in w.kpis([("<t>", "1", "", "flat")])


# --- report composition ------------------------------------------------------------------------------

def test_rates_by_category_get_ranked_and_diverging_bars_around_the_mean():
    report = compose(RATES)
    assert report["blocks"] == ["kpi tiles", "ranked bar", "diverging bar", "grid"]
    assert "Highest denial rate" in report["kpis"] and "17.3%" in report["kpis"] and "Dental" in report["kpis"]
    assert "Mean denial rate" in report["kpis"]                          # rates are averaged, never summed
    assert "below mean (favorable)" in report["rows"][0]                  # lower denial rate is better
    alpha = compose(RATES, rank="alpha")["rows"][0]
    assert alpha.index("Dental") < alpha.index("Medical") < alpha.index("Vision")


def test_counts_get_a_donut_with_shares_and_a_total():
    members = answer(["coverage_tier", "members"], [["EE", 50], ["ES", 30], ["EC", 15], ["FAM", 5]])
    report = compose(members)
    assert report["blocks"] == ["kpi tiles", "donut", "ranked bar", "grid"]
    assert "Total members" in report["kpis"] and ">100<" in report["kpis"] and "50%" in report["rows"][0]


def test_months_get_kpis_with_the_change_and_a_trend():
    rows = [["2025-01-01", 0.10], ["2025-02-01", 0.12], ["2025-03-01", 0.09]]
    report = compose(answer(["month", "denial_rate"], rows, {"type": "line", "x": "month", "y": ["denial_rate"]}))
    assert report["blocks"] == ["kpi tiles", "trend line", "diverging bar", "grid"]
    assert "▼ 3.0 pt vs Feb 2025" in report["kpis"] and 'delta up' in report["kpis"]   # a falling denial rate
    assert "<polyline" in report["rows"][0]


def test_a_monthly_table_charts_the_headline_rate_and_a_money_pair():
    columns = ["month", "premium_pmpm", "claims_pmpm", "medical_loss_ratio"]
    rows = [["2025-01-01", 680.0, 60.0, 0.09], ["2025-02-01", 681.0, 61.0, 0.09]]
    report = compose(answer(columns, rows, {"type": "table"}))
    assert report["blocks"] == ["kpi tiles", "trend line", "trend line (pair)", "grid"]
    assert "Medical loss ratio trend" in report["rows"][0] and "Premium PMPM vs claims PMPM" in report["rows"][0]


def test_grouped_bars_split_and_scatter_one_row_tiles_and_long_results_grid_only():
    rows = [[s, 0.1 * i, 0.05 * i] for i, s in enumerate(["CA", "OR", "WA", "NV"], start=1)]
    grouped = compose(answer(["state", "denial_rate", "approval_rate"], rows,
                             {"type": "grouped_bar", "x": "state", "y": ["denial_rate", "approval_rate"]}))
    assert grouped["blocks"] == ["kpi tiles", "split bar", "scatter", "grid"]
    single = compose(answer(["denial_rate", "swipes"], [[0.12, 400]], {"type": "metric", "y": ["denial_rate"]}))
    assert single["blocks"] == ["kpi tiles"] and single["grid"] == "" and "12.0%" in single["kpis"]
    many = compose(answer(["client", "claims"], [[f"c{i}", i] for i in range(40)]))
    assert many["blocks"] == ["kpi tiles", "grid"] and many["rows"] == []
    assert "40 rows · click a column to sort" in many["grid"]
    capped = compose({**answer(["client", "claims"], [[f"c{i}", i] for i in range(120)]), "row_count": 5000})
    assert capped["grid"].count("<tr>") == 121 and "first 120 of 5,000 rows (the API&#x27;s row cap)" in capped["grid"]
    assert compose({"status": "refused"}) == {"kpis": "", "rows": [], "blocks": [], "grid": ""}
    assert compose(answer(["client"], [["a"]]))["blocks"] == []           # nothing numeric: the grid alone


def test_text_helpers():
    assert cap(label("claims_paid_usd")) == "Claims paid ($)" and cap(label("premium_pmpm")) == "Premium PMPM"
    assert polarity("denial_rate") == -1 and polarity("approval_rate") == 1 and polarity("members") == 0
    assert compact(0.173, "rate") == "17%" and compact(1_250_000, "money") == "$1.2M"
    assert compact(3400, "number") == "3.4k"
    assert narrative("Rate went from 9.3% in Jan 2025 to 4.6%; <b>") == (
        "Rate went from <b>9.3%</b> in Jan 2025 to <b>4.6%</b>; &lt;b&gt;")
    assert title_of({"question": "q", "chart": {"title": "denial rate by state"}}) == "Denial rate by state"
    assert title_of({"question": "q"}, "Saved name") == "Saved name" and title_of({"question": "q"}) == "q"


# --- theme pieces ------------------------------------------------------------------------------------

def test_css_carries_the_concept_tokens_for_each_mode_and_the_active_items():
    light, dark = theme.css("light", ("nav-ask", "tab-views")), theme.css("dark")
    assert "--plane:#f9f9f7" in light and "--s1:#2a78d6" in light and "color-scheme:light" in light
    assert "--plane:#0d0d0d" in dark and "--s1:#3987e5" in dark
    assert ".st-key-rail .st-key-nav-ask .stButton button" in light and ".st-key-tabs .st-key-tab-views" in light


def test_pipeline_steps_trace_and_checks():
    steps = [{"name": n, "status": "done", "ms": 12.0} for n in ("Understand", "Execute")]
    assert theme.steps(steps).count("step done") == 2 and "12 ms" in theme.steps(steps)
    running = theme.steps([{"name": "a"}, {"name": "b"}, {"name": "c"}], running=1)
    assert "step done" in running and "step run" in running and "step skipped" in running
    sql = theme.highlight_sql("select a from t where b = 'x<y'", "checked")
    assert '<span class="kw">SELECT</span>' in sql and "x&lt;y" in sql and '<span class="cm">-- checked</span>' in sql
    pills = theme.check_pills([{"label": "tenant filter injected", "status": "applied", "detail": "d"},
                               {"label": "small cells suppressed", "status": "warning", "detail": None}])
    assert 'class="c applied"' in pills and 'class="c warning"' in pills and "! small cells" in pills
    assert theme.check_pills([]) == ""
    trace = theme.trace([("Source chosen", "<code>v</code>")], "select a from t where b = 'x'", None, [])
    assert "<details" in trace and "Source chosen" in trace
    assert 'class="copysql"' in trace and "data-sql=\"SELECT\n  a\nFROM t\nWHERE\n  b = &#x27;x&#x27;\"" in trace
    assert "copysql" not in theme.trace([], None, None, [])
    assert "<script>" in theme.INTERACTIONS_JS and "table.grid[data-sortable] th" in theme.INTERACTIONS_JS
    assert "<code>abc123</code>" in theme.audit_note("abc123") and "request ID" not in theme.audit_note()


def test_governance_pieces():
    assert "width:86%" in theme.confidence_bar("high", ["every check passed"])
    assert "Medium" in theme.confidence_bar("medium", []) and theme.confidence_bar(None, []).count("—") == 1
    assert 'class="v ok"' in theme.gov_line("PHI", "masked", "ok")
    assert "&lt;x&gt;" in theme.status_card("t", ["<x>"])
    view = {"name": "v", "description": "d" * 200, "domain": "cards", "grain": "row",
            "columns": [{"name": "member_id", "description": "id", "phi": True}], "phi_columns": ["member_id"]}
    row = theme.view_row(view)
    assert "pill phi" in row and "…" in row and "member_id" in row
    assert "non-PHI" in theme.view_row({**view, "phi_columns": [], "columns": []})


# --- exports and the client --------------------------------------------------------------------------

def test_exports_keep_the_result_and_its_provenance():
    result = {"question": "Denials?", "summary": "s", "sql": "SELECT 1", "row_count": 1, "data_version": "data-v2.0",
              "model": "m", "prompt_version": "p", "request_id": "r", "columns": ["c", "v"], "rows": [["a", 1]]}
    assert to_csv(["c", "v"], [["a", 1]]) == b"c,v\r\na,1\r\n"
    book = openpyxl.load_workbook(io.BytesIO(to_excel(result)))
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
    assert len(signed_in.catalog()["views"]) == 14
    result = signed_in.ask("Denial rate by service category?")
    assert signed_in.feedback(result["request_id"], "up")["status"] == "recorded"
    report = signed_in.save_report("Denials", result["question"], result["sql"], result["chart"])
    assert signed_in.run_report(report["id"])["status"] == "ok" and len(signed_in.reports()) == 1
    assert signed_in.schedule_report(report["id"], {"frequency": "daily"})["schedule"]["frequency"] == "daily"
    assert signed_in.delete_report(report["id"]) is None and signed_in.templates() == []
    with pytest.raises(ApiError) as error:
        ApiClient(session=session).whoami()                       # no IAP header: not signed in
    assert error.value.status_code == 401 and error.value.detail == "Not signed in"
    with pytest.raises(ApiError, match="503"):
        signed_in.predict_schema()


def test_client_can_view_as_another_configured_user_on_local_runs(tmp_path):
    settings = {**DEFAULTS, "users": USERS, "reports_file": str(tmp_path / "r.json")}
    local = ApiClient(session=TestClient(create_app(settings, FakeEngine())))
    local.set_user("broker@example.com")
    assert local.headers[DEV_USER_HEADER] == "broker@example.com" and local.whoami()["role"] == "broker"
    local.set_user(None)
    assert DEV_USER_HEADER not in local.headers and local.whoami()["role"] == "internal"
