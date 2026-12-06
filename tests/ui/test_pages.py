"""The app (NSH's design concept) runs headless with Streamlit's AppTest, against the API with the fake engine."""
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from nsh_pipeline.api.app import DEFAULTS, create_app
from nsh_pipeline.api.engine import FakeEngine
from nsh_pipeline.ui.client import ApiClient

from tests.api.test_app import USERS

TEMPLATES = [{"name": "Monthly MLR report", "domain": "reserves", "question": "Denial rate by service category?"},
             {"name": "Fails", "domain": "cards", "question": "this will fail"}]


def shell():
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
    return ApiClient(session=TestClient(create_app(settings, FakeEngine(), denial_model=model)))


def run(client, script=shell, **state) -> AppTest:
    at = AppTest.from_function(script, default_timeout=60)
    at.session_state["api_client"] = client
    for key, value in state.items():
        at.session_state[key] = value
    return at.run()


def page(at: AppTest) -> str:
    """Everything the app drew as HTML (st.html, and st.markdown for the SVG charts)."""
    return " ".join([e.proto.body for e in at.get("html")] + [m.value for m in at.markdown])


def click(at: AppTest, key: str) -> AppTest:
    at.button(key=key).click().run()
    assert not at.exception, at.exception
    return at


# --- the shell ---------------------------------------------------------------------------------------

def test_shell_draws_the_concept_layout(client):
    at = run(client)
    assert not at.exception
    html = page(at)
    assert "NSH&nbsp;Reporting" in html and "PHI-minimized" in html and "Agentic reporting on the governed" in html
    assert "Trust &amp; governance" in html and "Ask a question to generate a report" in html
    assert "data <b>data-v2.0</b>" in html and "denial model <b>v1</b>" in html
    labels = {b.key: b.label for b in at.button if b.key}
    assert labels["nav-cat-views"] == "Governed views `15`" and labels["nav-cat-metrics"] == "Defined metrics `71`"
    assert labels["nav-dom-reserves"] == "◷ Reserves & MLR" and "nav-risk" in labels      # internal users score
    assert "act-save-go" not in labels and at.button(key="sug-0").label == "Monthly MLR report"


def test_unknown_users_see_access_denied(tmp_path):
    settings = {**DEFAULTS, "users": USERS, "dev_user": "nobody@example.com", "reports_file": str(tmp_path / "r")}
    at = run(ApiClient(session=TestClient(create_app(settings, FakeEngine()))))
    assert not at.exception and "Access denied" in page(at)


def test_theme_button_swaps_in_the_dark_tokens(client):
    at = click(run(client), "theme-btn")
    assert at.session_state["mode"] == "dark" and "--plane:#0d0d0d" in page(at)
    assert at.query_params["theme"] in ("dark", ["dark"])
    assert run(client, mode="light").session_state["mode"] == "light"


def test_view_as_switches_to_a_broker_scope(client):
    at = run(client)
    at.selectbox(key="view_as").select("broker@example.com").run()
    assert not at.exception and at.session_state["me"]["role"] == "broker"
    html = page(at)
    assert "Your role sees <b>2 clients</b>" in html and "server-side ✓" in html
    assert "nav-risk" not in {b.key for b in at.button if b.key}            # brokers never see risk scores


# --- ask: pipeline, report, governance ---------------------------------------------------------------

def test_a_suggestion_runs_the_pipeline_and_composes_the_report(client):
    at = click(run(client), "sug-0")
    answer = at.session_state["answer"]
    assert answer["status"] == "ok" and answer["_name"] == "Monthly MLR report"
    html = page(at)
    assert html.count("step done") == 7 and "Reasoning &amp; generated query" in html
    assert "<h2>Monthly MLR report</h2>" in html and "Dental" in html and "Highest denial rate" in html
    assert 'class="w on">▬ Ranked' in html and 'class="w on">⇄ Diverging' in html   # the widgets this report used
    assert "no validator ran" in html and "Medium" in html                  # the fake engine has no guard
    assert f"<code>{answer['request_id']}</code>" in html and 'class="copysql"' in html   # request id, copy SQL
    assert 'data-sortable="1"' in html and "click a column to sort" in html
    scripted = [e.proto for e in at.get("html") if "<script>" in e.proto.body]
    assert len(scripted) == 2 and all(p.unsafe_allow_javascript for p in scripted)  # pipeline card and grid
    assert at.text_input(key=f"save-name-{answer['request_id']}").value == "Monthly MLR report"
    click(at, "chip-rank")
    assert at.session_state["rank"] == "alpha"


def test_typed_questions_can_clarify_reply_and_fail(client):
    at = run(client)
    at.text_input(key="q").input("Which client is best?")
    next(b for b in at.button if b.label == "Generate ▸").click().run()
    assert at.session_state["answer"]["status"] == "clarify" and "One more detail" in page(at)
    reply = next(t for t in at.text_input if (t.key or "").startswith("reply-"))
    reply.input("by denial rate")
    next(b for b in at.button if b.label == "Reply ▸").click().run()
    assert not at.exception and at.session_state["answer"]["question"] == "by denial rate"
    at.text_input(key="q").input("this will fail")
    next(b for b in at.button if b.label == "Generate ▸").click().run()
    assert at.session_state["answer"]["status"] == "failed" and "Something went wrong" in page(at)


def test_save_as_a_named_recipe_then_rerun_it_from_the_rail(client):
    at = click(run(client), "sug-0")
    at.text_input(key=f"save-name-{at.session_state['answer']['request_id']}").input("Dental *denials*").run()
    click(at, "act-save-go")
    reports = client.reports()
    assert [r["name"] for r in reports] == ["Dental *denials*"]
    assert any("Saved to recipes · Dental *denials*" in toast.value for toast in at.toast)
    assert "Saved as <b>Dental *denials*</b>" in page(at) and "act-save-go" not in {b.key for b in at.button}
    assert at.button(key=f"nav-saved-{reports[0]['id']}").label == r"◱ Dental \*denials\*"   # Markdown-escaped
    click(at, f"nav-saved-{reports[0]['id']}")
    assert at.session_state["answer"]["_report_id"] == reports[0]["id"]
    assert at.session_state["answer"]["status"] == "ok"


def test_recent_answers_reopen_without_asking_again(client):
    at = click(click(run(client), "sug-0"), "sug-1")
    recent = at.session_state["recent"]
    assert [a["status"] for a in recent] == ["failed", "ok"]
    first = recent[1]["request_id"]
    labels = {b.key: b.label for b in at.button if b.key}
    assert labels[f"nav-recent-{first}"] == "✓ Monthly MLR report" and labels[f"nav-recent-{recent[0]['request_id']}"] \
        == "✕ this will fail"
    click(at, f"nav-recent-{first}")
    assert at.session_state["answer"]["request_id"] == first and at.session_state["q"] == recent[1]["question"]
    assert "<h2>Monthly MLR report</h2>" in page(at) and f".st-key-nav-recent-{first} " in page(at)
    click(at, "sug-0")                                                      # asked again: one entry, now on top
    assert [a["_name"] for a in at.session_state["recent"]] == ["Monthly MLR report", "Fails"]


def test_new_report_clears_the_page(client):
    at = click(click(run(client), "sug-0"), "nav-new")
    assert at.session_state["answer"] is None and "Ask a question to generate a report" in page(at)


# --- gallery and catalog -----------------------------------------------------------------------------

def test_gallery_runs_report_types_and_manages_saved_reports(client):
    report = client.save_report("My denials", "Denial rate by service category?", "SELECT 1")
    plain = client.save_report("Plain", "Denial rate by service category?", "SELECT 1")
    client.schedule_report(report["id"], {"frequency": "weekly", "weekday": 0, "hour_utc": 7, "recipients": []})
    at = click(run(client), "nav-gallery")
    html = page(at)
    assert "Saved reports &amp; recipes" in html and "Fails" in html and "My denials" in html
    assert "Not scheduled" in html and "next run Mon " in html and ", 07:00 UTC" in html
    saved = at.button(key=f"nav-saved-{report['id']}")
    assert saved.label == "◷ My denials" and "next run Mon" in saved.help         # scheduled: the clock icon
    assert at.button(key=f"nav-saved-{plain['id']}").label == "◱ Plain"
    click(at, f"del-{plain['id']}")
    click(at, f"del-{report['id']}")
    assert client.reports() == []
    click(at, "nav-dom-reserves")
    assert "Reserves &amp; MLR reports" in page(at) and "<h3>Fails</h3>" not in page(at)
    click(at, "gal-0")
    assert at.session_state["view"] == "ask" and at.session_state["answer"]["status"] == "ok"


def test_catalog_tabs_and_glossary_filter(client):
    at = click(run(client), "nav-cat-views")
    assert "Data awareness — semantic layer" in page(at) and "swipes_view" in page(at)
    click(at, "tab-metrics")
    assert 'class="metric"' in page(at)
    click(at, "tab-glossary")
    everything = page(at).count('class="gterm"')
    at.text_input(key="gsearch").input("loss ratio").run()
    assert 0 < page(at).count('class="gterm"') < everything
    click(at, "tab-sources")
    assert "Nothing to show" in page(at)                                    # no warehouse in this test


# --- denial risk -------------------------------------------------------------------------------------

def test_risk_view_scores_a_swipe(client):
    at = click(run(client), "nav-risk")
    assert "Swipe denial risk" in page(at)
    next(b for b in at.button if b.label == "Score swipe").click().run()
    assert not at.exception and "Likely denied" in page(at)   # threshold 0: every swipe is predicted denied


def test_risk_view_without_a_model(tmp_path):
    settings = {**DEFAULTS, "users": USERS, "reports_file": str(tmp_path / "r.json")}
    no_model = ApiClient(session=TestClient(create_app(settings, FakeEngine(), denial_model=None)))
    at = run(no_model, view="risk")
    assert not at.exception and "No production denial model" in page(at)


def test_batch_scoring_refuses_identifiers_and_scores_features(client):
    import pandas as pd

    from nsh_pipeline.ui.views import batch_html, prepare_batch, score_batch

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
    assert "Swipes scored" in batch_html(scored, threshold) and "<svg" in batch_html(scored, threshold)


# --- callbacks and the schedule form -----------------------------------------------------------------

def feedback_script():
    import streamlit as st

    from nsh_pipeline.ui import views

    st.session_state["fb-k"] = 0
    views._send_feedback(st.session_state.answer["request_id"], "fb-k")
    views._send_feedback(st.session_state.answer["request_id"], "missing-key")


def test_feedback_reaches_the_api(client):
    at = run(client, feedback_script, answer=client.ask("Denial rate by service category?"))
    assert not at.exception and any("feedback recorded" in toast.value for toast in at.toast)


def schedule_script():
    import streamlit as st

    from nsh_pipeline.ui import views

    views._schedule_form(None, st.session_state.answer)


def test_scheduling_the_report_on_screen_saves_it_first(client):
    answer = {**client.ask("Denial rate by service category?"), "_name": "Denials"}
    at = run(client, schedule_script, answer=answer)
    at.text_input[0].input("ops@example.com")
    next(b for b in at.button if b.label == "Confirm schedule").click().run()
    assert not at.exception
    [report] = client.reports()
    assert report["name"] == "Denials" and report["schedule"]["recipients"] == ["ops@example.com"]


def saved_schedule_script():
    import streamlit as st

    from nsh_pipeline.ui import views

    views._schedule_form(st.session_state.report)


def test_the_schedule_form_shows_the_next_run(client):
    report = client.save_report("Weekly", "Denial rate by service category?", "SELECT 1")
    scheduled = client.schedule_report(report["id"], {"frequency": "daily", "hour_utc": 6, "recipients": []})
    at = run(client, saved_schedule_script, report=scheduled)
    assert not at.exception and "next run <b>" in page(at) and "06:00 UTC</b>" in page(at)


def test_schedule_text():
    from nsh_pipeline.ui.views import _schedule_text

    assert _schedule_text({}) == "Not scheduled"
    assert _schedule_text({"schedule": {"frequency": "weekly", "weekday": 2, "hour_utc": 6,
                                        "recipients": ["a@x.com"]}}) == "Every Wednesday at 06:00 UTC → a@x.com"
    assert _schedule_text({"schedule": {"frequency": "monthly", "day": 3}}).startswith("Monthly on day 3 at 07:00")


def test_next_run_and_markdown_safe_labels():
    from nsh_pipeline.ui.views import _when, md_text

    assert _when("2026-12-07T07:00:00+00:00") == "Mon 7 Dec, 07:00 UTC" and _when(None) == ""
    assert md_text("claims_paid $5 [x] `y`") == r"claims\_paid \$5 \[x\] \`y\`"


def test_entry_script_runs_the_app(client):
    at = AppTest.from_file("../../src/nsh_pipeline/ui/app.py", default_timeout=60)
    at.session_state["api_client"] = client
    at.run()
    assert not at.exception and "Ask a question to generate a report" in page(at)
