"""Follow-up questions that change the report, the display switch, and trends split into one line per category."""
import json

from nsh_pipeline.ui import theme
from nsh_pipeline.ui.compose import compose
from nsh_pipeline.ui.followup import (
    MAX_FOLLOWUPS, can_follow_up, history_for, question_for, request_for, suggestions, thread_of, title_for,
)
from nsh_pipeline.ui.story import chapters

from tests.ui.test_pages import click, client, page, run  # noqa: F401 - client is a fixture

MLR = {"status": "ok", "request_id": "r1", "question": "What is the medical loss ratio by client type?",
       "sql": "SELECT client_type, mlr FROM pmpm_monthly GROUP BY 1", "views": ["pmpm_monthly", "clients_view"],
       "columns": ["client_type", "medical_loss_ratio"], "data_as_of": "2025-06-15",
       "rows": [["Fully Insured", 0.0997], ["Level-Funded", 0.0954], ["Self-Funded", 0.0954]], "row_count": 3}
MONTHS = ["2025-01-01", "2025-02-01", "2025-03-01", "2025-04-01"]
SPLIT = {"status": "ok", "columns": ["client_type", "month", "medical_loss_ratio"], "chart": {"type": "table"},
         "rows": [[t, m, 0.09 + i / 100 + j / 1000] for i, t in enumerate(["Fully Insured", "Self-Funded"])
                  for j, m in enumerate(MONTHS)], "row_count": 8}


# --- what a follow-up sends ------------------------------------------------------------------------

def test_a_follow_up_sends_the_thread_and_the_previous_sql():
    request = request_for(MLR, " only Fully Insured ", "Medical loss ratio by client type")
    assert request["question"] == "What is the medical loss ratio by client type? Follow-up: only Fully Insured"
    assert request["thread"] == [MLR["question"], "only Fully Insured"] and request["parent"] == "r1"
    assert request["name"] == "Medical loss ratio by client type · Only Fully Insured"
    user, assistant = request["history"]
    assert user == {"role": "user", "content": MLR["question"]} and assistant["role"] == "assistant"
    assert json.loads(assistant["content"]) == {"action": "sql", "views": MLR["views"], "sql": MLR["sql"]}
    chained = request_for({**MLR, "_thread": request["thread"], "question": request["question"]}, "by month", "T")
    assert chained["question"].endswith("Follow-up: only Fully Insured Follow-up: by month")
    assert chained["history"][0]["content"] == request["question"]


def test_follow_up_limits():
    assert can_follow_up(MLR) and not can_follow_up({**MLR, "status": "refused"}) and not can_follow_up(None)
    assert not can_follow_up({**MLR, "sql": None})
    assert not can_follow_up({**MLR, "_thread": ["q"] * (MAX_FOLLOWUPS + 1)})
    assert history_for({**MLR, "sql": "SELECT " + "x, " * 1000}) == [] and history_for({**MLR, "sql": None}) == []
    assert len(question_for(["q" * 990, "more words here"])) == 1000
    assert title_for("T" * 119, "x").endswith("…") and len(title_for("T" * 119, "x")) == 120
    assert thread_of({"question": "q"}) == ["q"]


def test_suggestions_fit_the_shape_of_the_result():
    assert suggestions(MLR) == ["Only Fully Insured", "Split it by month"]
    assert suggestions(SPLIT | {"data_as_of": "2025-06-15"}) == ["Only Fully Insured", "Only 2025"]
    many = {**MLR, "rows": [[f"S{i}", i / 10] for i in range(8)]}
    assert suggestions(many) == ["Only S0", "Split it by month", "Top 5 only"]
    assert suggestions({**MLR, "_thread": [MLR["question"], "only fully insured"]}) == ["Split it by month"]
    assert suggestions({"status": "clarify"}) == [] and suggestions({**MLR, "rows": []}) == []


# --- the layout: one line per category, and the display switch ---------------------------------------

def test_a_trend_with_a_category_draws_one_line_per_category():
    composed = compose(SPLIT)
    assert composed["blocks"] == ["kpi tiles", "trend line (by client type)", "grid"]
    body = "".join(composed["rows"])
    assert "Medical loss ratio by client type" in body and "one line per client type" in body
    assert body.count("<polyline") == 2 and "Fully Insured" in composed["kpis"] and "Self-Funded" in composed["kpis"]
    four = {**SPLIT, "rows": [[f"T{i}", m, 0.1] for i in range(4) for m in MONTHS], "row_count": 16}
    assert "trend line (by client type)" not in compose(four)["blocks"]     # 4 categories: more than the colours
    one = {**SPLIT, "rows": [["Fully Insured", m, 0.1] for m in MONTHS], "row_count": 4}
    assert compose(one)["blocks"][1] == "trend line"


def test_the_table_view_shows_the_same_rows_without_charts():
    table = compose(MLR, layout="table")
    assert table["blocks"] == ["grid"] and table["kpis"] == "" and table["rows"] == []
    assert "Fully Insured" in table["grid"]


# --- how the panel and breadcrumb tell it --------------------------------------------------------------

def test_the_story_and_breadcrumb_show_the_thread():
    thread = [MLR["question"], "only Fully Insured", "split it <by> month"]
    found = chapters({**MLR, "_thread": thread}, compose(MLR))
    assert found[0]["title"] == "Followed up on the previous report" and len(found[0]["items"]) == 3
    assert "earlier questions and the previous SQL" in found[0]["items"][-1][1]
    assert "&lt;by&gt;" in found[0]["items"][-1][1]
    assert chapters(MLR, compose(MLR))[0]["title"] != "Followed up on the previous report"
    crumb = theme.thread(thread)
    assert crumb.count('class="t"') == 2 and "<b>split it &lt;by&gt; month</b>" in crumb
    split = chapters(SPLIT, compose(SPLIT))
    shown = next(c for c in split if c["title"] == "Chose how to show it")
    assert any("one line per client type over time" in html for _, html in shown["items"])


# --- in the app ----------------------------------------------------------------------------------------

def test_a_follow_up_changes_the_report_and_can_go_back(client):  # noqa: F811 - the fixture
    sent = []
    ask = client.ask

    def spy(question, history=None):
        sent.append((question, history))
        return ask(question, history)

    client.ask = spy
    at = click(run(client), "sug-0")
    parent = at.session_state["answer"]
    assert at.button(key="followchip-0").label == "Only Dental"
    click(at, "followchip-0")
    answer = at.session_state["answer"]
    question, history = sent[-1]
    assert question == "Denial rate by service category? Follow-up: Only Dental"
    assert history[0]["content"] == parent["question"] and json.loads(history[1]["content"])["sql"] == parent["sql"]
    assert answer["_thread"] == [parent["question"], "Only Dental"] and answer["_parent"] == parent["request_id"]
    assert answer["_name"] == "Monthly MLR report · Only Dental"
    html = page(at)
    assert "Follow-up of" in html and "<b>Only Dental</b>" in html and "Followed up on the previous report" in html
    at.text_input(key=f"follow-q-{answer['request_id']}").input("split it by month")
    next(b for b in at.button if b.label == "Refine ▸").click().run()
    assert not at.exception and sent[-1][0].endswith("Follow-up: Only Dental Follow-up: split it by month")
    assert at.session_state["answer"]["_thread"][-1] == "split it by month"
    click(at, "thread-back")
    assert at.session_state["answer"]["request_id"] == answer["request_id"]


def test_the_display_switch_shows_the_table_alone(client):  # noqa: F811 - the fixture
    at = click(run(client), "sug-0")
    assert at.button(key="chip-layout").label == "View **charts** ▾"
    click(at, "chip-layout")
    assert at.session_state["layout"] == "table" and at.button(key="chip-layout").label == "View **table** ▾"
    html = page(at)
    assert 'class="w on">▬ Ranked' not in html and 'data-sortable="1"' in html
    click(at, "followchip-0")
    assert at.session_state["layout"] == "auto"                     # a new answer starts with its composed layout


def test_a_result_without_numbers_draws_without_kpi_tiles(client):  # noqa: F811 - the fixture
    states = {"status": "ok", "request_id": "r9", "question": "Which states have clients?", "sql": "SELECT 1",
              "columns": ["state"], "rows": [["OR"], ["WA"]], "row_count": 2}
    at = run(client, answer=states)
    assert not at.exception and "Which states have clients?" in page(at)


def test_a_year_followed_by_a_comma_is_not_bolded():
    from nsh_pipeline.ui.compose import narrative
    text = narrative("In Jun 2025, the rate was 7.7% over 1,108 rows.")
    assert "Jun 2025," in text and "<b>7.7%</b>" in text and "<b>1,108</b>" in text
