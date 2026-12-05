"""The app's pages run headless with Streamlit's AppTest, against the API with the fake engine (offline)."""
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from nsh_pipeline.api.app import DEFAULTS, create_app
from nsh_pipeline.api.engine import FakeEngine
from nsh_pipeline.ui.client import ApiClient

from tests.api.test_app import USERS

TEMPLATES = [{"name": "Monthly MLR report", "domain": "reserves", "question": "Denial rate by service category?"},
             {"name": "Fails", "domain": "cards", "question": "this will fail"}]


def ask_script():
    from nsh_pipeline.ui import theme, views
    import streamlit as st

    st.html(theme.CSS)
    views.ask_page()


def reports_script():
    from nsh_pipeline.ui import views

    views.reports_page()


def risk_script():
    from nsh_pipeline.ui import views

    views.risk_page()


def shell_script():
    from nsh_pipeline.ui import views

    views.run()


@pytest.fixture()
def client(tmp_path, stub_model_dir):
    from nsh_pipeline.api.denial import DenialModel
    from nsh_pipeline.modeling.artifacts import load_model

    pipeline, _ = load_model(stub_model_dir / "best")
    settings = {**DEFAULTS, "users": USERS, "report_templates": TEMPLATES, "data_version": "data-v2.0",
                "reports_file": str(tmp_path / "reports.json"), "feedback_file": str(tmp_path / "fb.jsonl")}
    model = DenialModel(pipeline, "v1", 0.0, "logistic_regression", "dir")
    app = create_app(settings, FakeEngine(), denial_model=model)
    return ApiClient(session=TestClient(app))


def run(script, client) -> AppTest:
    at = AppTest.from_function(script, default_timeout=60)
    at.session_state["api_client"] = client
    return at.run()


def html(at: AppTest) -> str:
    """All st.html output, main area and sidebar."""
    return " ".join(element.proto.body for element in list(at.get("html")) + list(at.sidebar.get("html")))


def test_ask_page_answers_with_a_report_card(client):
    at = run(ask_script, client)
    assert not at.exception and "Ask the book of business" in html(at)
    at.text_input[0].input("Denial rate by service category?")
    at.button[0].click().run()
    assert not at.exception
    answer = at.session_state["answers"][0]
    assert answer["status"] == "ok" and answer["chart"]["type"] == "bar"
    page = html(at)
    assert "Dental (14.2%)" in page and "SQL on governed views" in page
    assert [tab.label for tab in at.tabs] == ["Chart", "Table", "SQL"]


def test_ask_page_shows_clarifications_and_failures(client):
    at = run(ask_script, client)
    at.text_input[0].input("Which client is best?")
    at.button[0].click().run()
    assert "Best by which metric" in html(at) and at.session_state["answers"][0]["status"] == "clarify"
    at.text_input[0].input("this will fail")
    at.button[0].click().run()
    assert "Something went wrong" in html(at) and not at.exception


def test_reports_page_runs_a_template_and_lists_saved_reports(client):
    client.save_report("My denials", "Denial rate by service category?", "SELECT 1")
    at = run(reports_script, client)
    assert not at.exception
    page = html(at)
    assert "Monthly MLR report" in page and "My denials" in page and "Not scheduled" in page
    next(b for b in at.button if b.label == "Run").click().run()   # the first template
    assert not at.exception and at.session_state["report_result"]["_name"] == "Monthly MLR report"


def test_risk_page_scores_a_swipe(client):
    at = run(risk_script, client)
    assert not at.exception and "Swipe denial risk" in html(at)
    next(b for b in at.button if b.label == "Score swipe").click().run()
    assert not at.exception and "Likely denied" in html(at)   # threshold 0: every swipe is predicted denied


def test_shell_shows_identity_and_platform(client):
    at = run(shell_script, client)
    assert not at.exception
    page = html(at)
    assert "analyst@example.com" in page and "fake-data" in page and "denial model <b>v1</b>" in page


def save_and_feedback_script():
    import streamlit as st

    from nsh_pipeline.ui import views

    answer = st.session_state.answer
    st.session_state["name-k"] = "Saved from test"
    views._save_report(answer, "name-k")
    st.session_state["fb-k"] = 0
    views._send_feedback(answer["request_id"], "fb-k")
    views._send_feedback(answer["request_id"], "missing-key")


def test_save_and_feedback_callbacks_reach_the_api(client):
    answer = client.ask("Denial rate by service category?")
    at = AppTest.from_function(save_and_feedback_script, default_timeout=60)
    at.session_state["api_client"], at.session_state["answer"] = client, answer
    at.run()
    assert not at.exception
    assert [r["name"] for r in client.reports()] == ["Saved from test"]
    assert any("feedback recorded" in toast.value for toast in at.toast)


def test_saved_report_can_be_rerun_and_deleted(client):
    report = client.save_report("My denials", "Denial rate by service category?", "SELECT 1")
    at = run(reports_script, client)
    run_buttons = [b for b in at.button if b.label == "Run"]
    run_buttons[-1].click().run()                                  # the saved report's Run (after the templates)
    assert not at.exception and at.session_state["report_result"]["sql"] == "SELECT 1"
    next(b for b in at.button if b.label == "Delete").click().run()
    assert not at.exception and client.reports() == [] and report["id"]


def test_schedule_text_and_risk_page_without_a_model(tmp_path):
    from nsh_pipeline.ui.views import _schedule_text

    assert _schedule_text({}) == "Not scheduled"
    assert _schedule_text({"schedule": {"frequency": "weekly", "weekday": 2, "hour_utc": 6,
                                        "recipients": ["a@x.com"]}}) == "Every Wednesday at 06:00 UTC → a@x.com"
    assert _schedule_text({"schedule": {"frequency": "monthly", "day": 3}}).startswith("Monthly on day 3 at 07:00")
    settings = {**DEFAULTS, "users": USERS, "reports_file": str(tmp_path / "r.json")}
    no_model = ApiClient(session=TestClient(create_app(settings, FakeEngine(), denial_model=None)))
    at = run(risk_script, no_model)
    assert not at.exception and "No production denial model" in html(at)


def test_batch_scoring_refuses_identifiers_and_scores_features(client):
    import pandas as pd

    from nsh_pipeline.ui.views import prepare_batch, score_batch

    schema = client.predict_schema()
    features = {"amount_usd": 120.0, "plan_deductible": 1500.0, "tenure_days": 400, "prior_denials_90d": 0,
                "service_month": 6, "service_category": "Dental", "coverage_tier": "EE", "carrier": "Aetna",
                "age_band": "26-34", "group_size_bucket": "10-24", "state": "CA", "is_debit_card": "yes"}
    batch, problem = prepare_batch(pd.DataFrame([{**features, "member_name": "Jane Doe"}]), schema)
    assert batch is None and "member_name" in problem
    batch, problem = prepare_batch(pd.DataFrame([features, features]), schema)
    assert problem is None and batch["is_debit_card"].tolist() == [True, True]
    scored, threshold = score_batch(client, batch)
    assert list(scored.columns[-2:]) == ["denial_probability", "predicted_denied"] and threshold == 0.0


def test_entry_script_runs_the_app(client):
    at = AppTest.from_file("../../src/nsh_pipeline/ui/app.py", default_timeout=60)
    at.session_state["api_client"] = client
    at.run()
    assert not at.exception and "Ask the book of business" in html(at)
