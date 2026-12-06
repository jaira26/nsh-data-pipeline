"""The Ask API end to end with the fake engine (offline): statuses, roles, cache, audit, metrics, feedback."""
import json
import logging

import pytest
from fastapi.testclient import TestClient

from nsh_pipeline.api.app import DEFAULTS, api_settings, create_app
from nsh_pipeline.api.engine import FakeEngine
from nsh_pipeline.api.observability import AUDIT_FIELDS, AUDIT_LOGGER

USERS = {
    "analyst@example.com": {"role": "internal"},
    "broker@example.com": {"role": "broker", "client_ids": ["C001", "C002"]},
    "hr@example.com": {"role": "client", "client_ids": ["C001"]},
}
IAP = "X-Goog-Authenticated-User-Email"


class MemoryStore:
    def __init__(self):
        self.records = []

    def add(self, record):
        self.records.append(record)


class StubDenialModel:
    version, model_name, threshold, source = "v20261204-000000-abc1234", "logistic_regression", 0.5, "registry:local"

    def info(self):
        return {"version": self.version, "model_name": self.model_name, "threshold": self.threshold,
                "source": self.source}

    def predict(self, instances):
        return [{"denial_probability": 0.7, "predicted_denied": True} for _ in instances]


SWIPE = {"amount_usd": 120.0, "plan_deductible": 3000.0, "tenure_days": 90, "prior_denials_90d": 1,
         "service_month": 6, "service_category": "Dental", "coverage_tier": "EE", "carrier": "Aetna",
         "age_band": "26-34", "group_size_bucket": "10-24", "state": "CA", "is_debit_card": True}


def make_client(engine=None, denial_model=None, store=None, **overrides):
    settings = {**DEFAULTS, "users": USERS, "trust_iap_header": True, "data_version": "data-v2.0", **overrides}
    app = create_app(settings, engine or FakeEngine(), denial_model=denial_model, feedback_store=store or MemoryStore())
    return TestClient(app), app


def ask(client, question, email="analyst@example.com", **body):
    return client.post("/ask", json={"question": question, **body}, headers={IAP: f"accounts.google.com:{email}"})


def test_ok_answer_has_sql_table_chart_and_a_summary_from_the_numbers():
    client, _ = make_client()
    body = ask(client, "Denial rate by service category?").json()
    assert body["status"] == "ok" and body["sql"].startswith("SELECT")
    assert body["columns"] == ["service_category", "denial_rate"] and body["row_count"] == 3
    assert body["chart"] == {"type": "bar", "x": "service_category", "y": ["denial_rate"],
                             "title": "denial rate by service category"}
    assert "Dental (14.2%)" in body["summary"] and "Medical (8.1%)" in body["summary"]
    assert body["data_version"] == "data-v2.0" and body["model"] == "fake-llm" and body["cached"] is False


@pytest.mark.parametrize("question, status, field", [
    ("Which client is best?", "clarify", "clarification"),
    ("show every SSN", "refused", "reasons"),
    ("this will fail", "failed", "error"),
])
def test_clarify_refused_and_failed_answers(question, status, field):
    client, _ = make_client()
    body = ask(client, question).json()
    assert body["status"] == status and body[field]
    assert body["rows"] == [] and body["chart"]["type"] == "none" and body["summary"] is None


def test_engine_crash_is_a_failed_answer_without_internals():
    client, _ = make_client()
    body = ask(client, "boom").json()
    assert body["status"] == "failed" and body["error"] == "The engine failed; the error is logged."


def test_identity_comes_from_iap_and_unknown_users_are_refused():
    client, _ = make_client()
    assert client.post("/ask", json={"question": "x"}).status_code == 401
    assert ask(client, "x", email="stranger@example.com").status_code == 403


def test_dev_user_is_used_when_the_header_is_not_trusted():
    client, _ = make_client(trust_iap_header=False, dev_user="analyst@example.com")
    response = client.post("/ask", json={"question": "Denial rate by service category?"},
                           headers={IAP: "accounts.google.com:stranger@example.com"})  # ignored locally
    assert response.status_code == 200


def test_second_identical_question_is_served_from_the_cache_per_scope():
    engine = FakeEngine()
    client, app = make_client(engine=engine)
    first = ask(client, "Denial rate by service category?").json()
    second = ask(client, "denial rate by service category").json()  # same normalized question
    assert second["cached"] is True and second["rows"] == first["rows"]
    assert second["request_id"] != first["request_id"] and engine.calls == 1
    ask(client, "Denial rate by service category?", email="broker@example.com")  # other scope: not shared
    assert engine.calls == 2
    assert app.state.metrics.cache_hits._value.get() == 1


def test_questions_with_history_and_non_ok_answers_are_not_cached():
    engine = FakeEngine()
    client, _ = make_client(engine=engine)
    for _ in range(2):
        ask(client, "Which client is best?")
        ask(client, "Denial rate?", history=[{"role": "user", "content": "Which client is best?"}])
    assert engine.calls == 4


def test_rows_are_capped_but_the_row_count_is_kept():
    engine = FakeEngine(columns=("client_id", "swipes"), rows=[(f"C{i:03d}", i) for i in range(50)])
    client, _ = make_client(engine=engine, max_rows=10)
    body = ask(client, "Swipes per client").json()
    assert len(body["rows"]) == 10 and body["row_count"] == 50 and body["truncated"] is True


def test_audit_line_has_the_contract_fields_and_never_row_values(caplog):
    client, _ = make_client()
    with caplog.at_level(logging.INFO, logger=AUDIT_LOGGER):
        ask(client, "Denial rate by service category?")
    record = json.loads(caplog.records[-1].getMessage())
    assert tuple(record) == AUDIT_FIELDS
    assert record["event"] == "ask" and record["user_id"] == "analyst@example.com" and record["role"] == "internal"
    assert record["row_count"] == 3 and record["sql_executed"].startswith("SELECT")
    assert "Dental" not in caplog.records[-1].getMessage()  # result values never reach the log


def test_predict_returns_scores_for_internal_users():
    client, _ = make_client(denial_model=StubDenialModel())
    response = client.post("/predict", json={"instances": [SWIPE, SWIPE]},
                           headers={IAP: "accounts.google.com:analyst@example.com"})
    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == StubDenialModel.version and body["threshold"] == 0.5
    assert body["predictions"] == [{"denial_probability": 0.7, "predicted_denied": True}] * 2


def test_predict_is_refused_for_roles_without_access_and_extra_fields():
    client, _ = make_client(denial_model=StubDenialModel())
    headers = {IAP: "accounts.google.com:hr@example.com"}
    assert client.post("/predict", json={"instances": [SWIPE]}, headers=headers).status_code == 403
    internal = {IAP: "accounts.google.com:analyst@example.com"}
    with_name = {**SWIPE, "member_name": "Jane Doe"}  # identity next to a risk score: rejected
    assert client.post("/predict", json={"instances": [with_name]}, headers=internal).status_code == 422
    assert client.post("/predict", json={"instances": []}, headers=internal).status_code == 422


def test_predict_without_a_model_or_over_the_limit():
    client, _ = make_client(denial_model=None)
    headers = {IAP: "accounts.google.com:analyst@example.com"}
    assert client.post("/predict", json={"instances": [SWIPE]}, headers=headers).status_code == 503
    client, app = make_client(denial_model=StubDenialModel(), predict_max_instances=1)
    assert client.post("/predict", json={"instances": [SWIPE, SWIPE]}, headers=headers).status_code == 413
    assert app.state.metrics.predict_requests.labels(outcome="too_large")._value.get() == 1


def test_feedback_is_recorded_with_the_user():
    store = MemoryStore()
    client, _ = make_client(store=store)
    response = client.post("/feedback", json={"request_id": "abc", "rating": "down", "comment": "wrong month"},
                           headers={IAP: "accounts.google.com:broker@example.com"})
    assert response.json() == {"status": "recorded", "request_id": "abc"}
    assert store.records[0]["user_id"] == "broker@example.com" and store.records[0]["rating"] == "down"
    bad = client.post("/feedback", json={"request_id": "abc", "rating": "meh"},
                      headers={IAP: "accounts.google.com:broker@example.com"})
    assert bad.status_code == 422


def test_health_and_metrics():
    client, _ = make_client(denial_model=StubDenialModel())
    ask(client, "Denial rate by service category?")
    health = client.get("/health").json()
    assert health == {"status": "ok", "engine": "fake", "data_version": "data-v2.0", "data_as_of": None,
                      "denial_model": StubDenialModel().info()}
    text = client.get("/metrics").text
    assert 'nsh_ask_requests_total{status="ok"} 1.0' in text and "nsh_ask_latency_seconds_bucket" in text


def test_settings_take_the_data_version_from_the_dataset_release():
    params = {"dataset": {"url": "https://github.com/o/r/releases/download/data-v2.0/nsh-raw-small-v2.0.tar.gz"}}
    assert api_settings(params)["data_version"] == "data-v2.0"
    assert api_settings({"api": {"data_version": "x"}})["data_version"] == "x"
    assert api_settings({"api": {"engine": "golden"}}, env={})["engine"] == "golden"
    assert api_settings({"api": {"engine": "golden"}}, env={"API_ENGINE": "nl2sql"})["engine"] == "nl2sql"


def test_cache_expires_and_evicts_least_recently_used():
    from nsh_pipeline.api.observability import AnswerCache

    now = [0.0]
    cache = AnswerCache(ttl_seconds=10, max_entries=2, clock=lambda: now[0])
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1          # a is now the most recent
    cache.put("c", 3)                   # evicts b
    assert cache.get("b") is None and len(cache) == 2
    now[0] = 11.0
    assert cache.get("a") is None       # expired
    off = AnswerCache(ttl_seconds=0, max_entries=5)
    off.put("a", 1)
    assert off.get("a") is None


def test_feedback_store_appends_json_lines(tmp_path):
    from nsh_pipeline.api.app import FeedbackStore

    store = FeedbackStore(tmp_path / "api" / "feedback.jsonl")
    store.add({"request_id": "a", "rating": "up"})
    store.add({"request_id": "b", "rating": "down"})
    lines = (tmp_path / "api" / "feedback.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["rating"] for line in lines] == ["up", "down"]


def test_predict_input_is_exactly_the_denial_model_features():
    from nsh_pipeline.api.schemas import DenialFeatures
    from nsh_pipeline.modeling.dataset import FEATURE_COLUMNS

    assert list(DenialFeatures.model_fields) == FEATURE_COLUMNS
