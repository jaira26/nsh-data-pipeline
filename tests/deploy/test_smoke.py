from nsh_pipeline.deploy.smoke import SAMPLE_SWIPE, smoke_test

VERSION = "v20261204-182504-fa01231"
HEALTHY = {"status": "ok", "denial_model": {"version": VERSION}}
PREDICTED = {"model_version": VERSION, "predictions": [{"denial_probability": 0.42, "predicted_denied": False}]}


def fake_http(responses):
    """responses: list of (status, body, latency) or an exception, consumed in call order."""
    calls = []

    def http(method, url, body=None, token=None, timeout=None):
        calls.append((method, url, body, token))
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item
    return http, calls


def test_healthy_revision_passes_and_sends_the_token():
    http, calls = fake_http([(200, HEALTHY, 50), (200, PREDICTED, 80)])
    result = smoke_test("https://x.run.app/", VERSION, token="t", http=http, sleep=lambda s: None)
    assert result["passed"] and result["reasons"] == []
    assert calls[0][:2] == ("GET", "https://x.run.app/health")
    assert calls[1][2] == {"instances": [SAMPLE_SWIPE]} and calls[1][3] == "t"


def test_cold_start_is_retried():
    http, calls = fake_http([OSError("refused"), (503, None, 5), (200, HEALTHY, 50), (200, PREDICTED, 80)])
    assert smoke_test("https://x", VERSION, http=http, sleep=lambda s: None)["passed"]
    assert len(calls) == 4


def test_wrong_model_version_fails():
    old = {"status": "ok", "denial_model": {"version": "v-old"}}
    http, _ = fake_http([(200, old, 50), (200, {**PREDICTED, "model_version": "v-old"}, 80)])
    result = smoke_test("https://x", VERSION, http=http, sleep=lambda s: None)
    assert not result["passed"]
    assert not result["checks"]["model_version"] and not result["checks"]["predict"]
    assert "expected" in result["reasons"][0]


def test_unreachable_service_fails_after_the_retries():
    http, calls = fake_http([OSError("down")] * 3 + [OSError("down")])
    result = smoke_test("https://x", VERSION, retries=3, http=http, sleep=lambda s: None)
    assert not result["passed"] and not result["checks"]["health"] and not result["checks"]["predict"]
    assert len(calls) == 4  # 3 health attempts + 1 predict


def test_predict_errors_and_slow_answers_fail():
    http, _ = fake_http([(200, HEALTHY, 50), (500, {"detail": "boom"}, 80)])
    assert not smoke_test("https://x", VERSION, http=http, sleep=lambda s: None)["checks"]["predict"]
    http, _ = fake_http([(200, HEALTHY, 50), (200, PREDICTED, 9000)])
    result = smoke_test("https://x", VERSION, max_latency_ms=3000, http=http, sleep=lambda s: None)
    assert not result["passed"] and not result["checks"]["latency"]


QUESTION = "What was the medical loss ratio by state for the first half of 2025?"


def test_ask_answers_a_golden_question():
    http, calls = fake_http([(200, HEALTHY, 50), (200, PREDICTED, 80), (200, {"status": "ok", "row_count": 12}, 400)])
    result = smoke_test("https://x", VERSION, http=http, sleep=lambda s: None, ask_question=QUESTION)
    assert result["passed"] and result["checks"]["ask"] and result["ask_latency_ms"] == 400
    assert calls[2][:3] == ("POST", "https://x/ask", {"question": QUESTION})


def test_a_refused_ask_fails_the_smoke_test():
    """The image without the semantic layer refused every question: the guard knew no governed views."""
    refused = {"status": "refused", "row_count": 0, "reasons": ["Only governed views from the semantic layer ..."]}
    http, _ = fake_http([(200, HEALTHY, 50), (200, PREDICTED, 80), (200, refused, 400)])
    result = smoke_test("https://x", VERSION, http=http, sleep=lambda s: None, ask_question=QUESTION)
    assert not result["passed"] and "governed views" in result["reasons"][0]

    http, _ = fake_http([(200, HEALTHY, 50), (200, PREDICTED, 80), OSError("reset")])
    assert not smoke_test("https://x", VERSION, http=http, sleep=lambda s: None, ask_question=QUESTION)["passed"]


def test_expect_engine_catches_the_golden_stand_in():
    """PR #64's first LLM deploy: an image older than API_ENGINE answered /ask with golden-sql and passed."""
    golden_health = {**HEALTHY, "engine": "golden"}
    golden_answer = {"status": "ok", "row_count": 10, "engine": "golden"}
    http, _ = fake_http([(200, golden_health, 50), (200, PREDICTED, 80), (200, golden_answer, 700)])
    result = smoke_test("https://x", VERSION, http=http, sleep=lambda s: None, ask_question=QUESTION,
                        expect_engine="nl2sql")
    assert not result["passed"] and not result["checks"]["engine"] and not result["checks"]["ask"]
    assert "deploy arp-api from main first" in result["reasons"][0]
    llm_health, llm_answer = {**HEALTHY, "engine": "nl2sql"}, {**golden_answer, "engine": "nl2sql"}
    http, _ = fake_http([(200, llm_health, 50), (200, PREDICTED, 80), (200, llm_answer, 9000)])
    assert smoke_test("https://x", VERSION, http=http, sleep=lambda s: None, ask_question=QUESTION,
                      expect_engine="nl2sql")["passed"]
