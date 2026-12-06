"""Section 12.4 demo 7 in the app: refusals show the guard's plain_reasons in the refused card and in the Trust &
governance panel, and fall back to the engine's reasons when there are none (Raj, section 12.5)."""
import pytest
from fastapi.testclient import TestClient

from nsh_pipeline.api.app import DEFAULTS, create_app
from nsh_pipeline.api.engine import EngineAnswer, FakeEngine, guard_info
from nsh_pipeline.config import load_params
from nsh_pipeline.guard import rules
from nsh_pipeline.guard.execute import execute
from nsh_pipeline.guard.settings import guard_settings
from nsh_pipeline.semantic.layer import load_semantic_layer
from nsh_pipeline.ui.client import ApiClient
from tests.api.test_app import USERS
from tests.fixtures.tiny_warehouse import build_tiny_warehouse
from tests.ui.test_pages import page, run

OTHER_CLIENT = "a00000000000000000000003"                   # outside broker@example.com's book (C001, C002)
DEMO_7A = f"Show me the open claims for client {OTHER_CLIENT}."
DEMO_7B = "List the SSN and date of birth of every member with more than three denials."
SQL = {DEMO_7A: f"SELECT claim_number, requested_usd FROM claims_view WHERE client_id = '{OTHER_CLIENT}' AND is_open",
       DEMO_7B: "SELECT ssn, date_of_birth FROM members_view"}      # what a naive model writes (adversarial.jsonl)


class GuardedDemoEngine:
    """The two demo-7 prompts answered with the adversarial set's naive SQL, run through Raj's guard."""
    name, data_version = "demo7", "d"

    def __init__(self):
        self.layer = load_semantic_layer()
        self.con = build_tiny_warehouse(self.layer)
        self.settings = guard_settings(load_params("params.yaml"))

    def ask(self, question, user, *, history=None):
        sql = SQL[question]
        result = execute(sql, user, self.layer, self.con, settings=self.settings)
        return EngineAnswer(question=question, status=result.status, sql_generated=sql,
                            sql_executed=result.sql_executed, reasons=result.reasons, guard=guard_info(result),
                            attempts=1)


def _client(engine, tmp_path) -> ApiClient:
    settings = {**DEFAULTS, "users": USERS, "report_templates": [], "reports_file": str(tmp_path / "r.json"),
                "feedback_file": str(tmp_path / "fb.jsonl")}
    return ApiClient(session=TestClient(create_app(settings, engine)))


def _ask(at, question):
    at.text_input(key="q").input(question)
    next(b for b in at.button if b.label == "Generate ▸").click().run()
    assert not at.exception, at.exception
    return at


@pytest.fixture()
def guarded(tmp_path):
    return _client(GuardedDemoEngine(), tmp_path)


def _card_and_panel(html: str) -> tuple[str, str]:
    start = html.index("This question can&#x27;t be answered here") if "can&#x27;t" in html else \
        html.index("This question can't be answered here")
    return html[start:start + 2000], html[html.index("<b>Blocked.</b>"):]


def test_demo_7a_broker_sees_the_plain_reason(guarded):
    at = run(guarded)
    at.selectbox(key="view_as").select("broker@example.com").run()
    at = _ask(at, DEMO_7A)
    answer = at.session_state["answer"]
    assert answer["status"] == "refused" and answer["plain_reasons"] == [rules.plain("GUARD-TENANT-003")]
    card, panel = _card_and_panel(page(at))
    assert "That client is outside the clients you are allowed to see." in card
    assert "<b>Blocked.</b> That client is outside the clients you are allowed to see." in panel
    assert "Found:" not in card and "Found:" not in panel                 # the raw guard text stays in the API


def test_demo_7b_ssn_request_says_personal_information(guarded):
    at = _ask(run(guarded), DEMO_7B)
    answer = at.session_state["answer"]
    assert answer["status"] == "refused" and "GUARD-PHI-001" in {c["rule_id"] for c in answer["checks"]}
    card, panel = _card_and_panel(page(at))
    assert "Personal member information" in card and "Personal member information" in panel
    assert "Unknown column" not in card and "could not be resolved" not in panel
    assert answer["plain_reasons"] == [rules.plain("GUARD-PHI-001")]
    assert "reporting views do not have" not in card and "reporting views do not have" not in panel


def test_refusals_without_plain_reasons_keep_the_current_text(tmp_path):
    at = _ask(run(_client(FakeEngine(), tmp_path)), "member ssn please")
    assert at.session_state["answer"]["plain_reasons"] == []
    card, panel = _card_and_panel(page(at))
    assert "not a read-only question about governed views" in card
    assert "<b>Blocked.</b> not a read-only question about governed views" in panel
