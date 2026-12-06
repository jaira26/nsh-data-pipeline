"""The app's deploy smoke test: health + page, then the app asks demo question 1 through the API."""
import json

from fastapi.testclient import TestClient

from nsh_pipeline.api.app import DEFAULTS, create_app
from nsh_pipeline.api.engine import FakeEngine
from nsh_pipeline.deploy import ui_smoke
from nsh_pipeline.ui.client import ApiClient

from tests.api.test_app import USERS

PAGE = '<html><body><div id="root"></div></body></html>'


class Response:
    def __init__(self, status_code, text):
        self.status_code, self.text = status_code, text


class AppSession:
    """The deployed app as seen over HTTP; `cold` requests answer 503 first (a starting revision)."""

    def __init__(self, cold=0, page=PAGE):
        self.cold, self.page, self.calls = cold, page, []

    def get(self, url, headers=None, timeout=None):
        self.calls.append((url, headers))
        if self.cold:
            self.cold -= 1
            return Response(503, "starting")
        return Response(200, "ok" if url.endswith("/_stcore/health") else self.page)


def api_client(tmp_path):
    settings = {**DEFAULTS, "users": USERS, "data_version": "data-v2.0", "reports_file": str(tmp_path / "r.json"),
                "feedback_file": str(tmp_path / "fb.jsonl"),
                "report_templates": [{"name": "Denials", "domain": "cards", "question": "Denial rate by category?"}]}
    return ApiClient(session=TestClient(create_app(settings, FakeEngine())))


def test_app_checks_retry_a_cold_start_and_send_the_token():
    session = AppSession(cold=2)
    checks = ui_smoke.check_app("https://arp-ui/", "tok", session=session, retries=5, wait=0)
    assert [c["passed"] for c in checks] == [True, True]
    assert session.calls[0] == ("https://arp-ui/_stcore/health", {"Authorization": "Bearer tok"})
    bad = ui_smoke.check_app("https://arp-ui", None, session=AppSession(page="<html>error</html>"), retries=1)
    assert bad[1] == {"check": "app_page", "passed": False, "detail": "HTTP 200"}


def test_the_app_asks_demo_question_one(tmp_path):
    result = ui_smoke.smoke("https://arp-ui", "https://arp-api", "Denial rate by service category?", "u", "a",
                            session=AppSession(), client=api_client(tmp_path), ask_timeout=60)
    assert result["passed"] and result["reason"] is None
    ask = result["checks"][-1]
    assert ask["check"] == "ask_in_app" and ask["detail"].startswith("status ok, 3 rows")


def test_a_failed_answer_or_a_down_app_fails_the_smoke_test(tmp_path):
    failed = ui_smoke.smoke("https://arp-ui", "https://arp-api", "this will fail", "u", "a",
                            session=AppSession(), client=api_client(tmp_path), ask_timeout=60)
    assert not failed["passed"] and failed["reason"].startswith("ask_in_app: status failed")
    down = ui_smoke.smoke("https://arp-ui", "https://arp-api", "q", "u", "a", session=AppSession(cold=99),
                          client=api_client(tmp_path), retries=1)
    assert not down["passed"] and [c["check"] for c in down["checks"]] == ["app_health", "app_page"]


def test_cli_writes_the_result_and_uses_demo_question_one(tmp_path, monkeypatch):
    seen = {}

    def fake_smoke(url, api_url, question, ui_token, api_token, **kw):
        seen.update(question=question, ui=ui_token, api=api_token, **kw)
        return {"passed": False, "checks": [], "reason": "x"}
    monkeypatch.setattr(ui_smoke, "smoke", fake_smoke)
    monkeypatch.setenv("UI_ID_TOKEN", "ui-tok")
    monkeypatch.setenv("ID_TOKEN", "api-tok")
    out = tmp_path / "smoke.json"
    assert ui_smoke.main(["--url", "u", "--api-url", "a", "--out", str(out)]) == 1
    assert seen["question"].startswith("What was the medical loss ratio by state")
    assert (seen["ui"], seen["api"]) == ("ui-tok", "api-tok") and json.loads(out.read_text())["reason"] == "x"
