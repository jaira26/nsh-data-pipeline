"""LLM clients with a fake HTTP layer: request shape, parsing, retries, digest, backend choice."""
import urllib.error

import pytest

from nsh_pipeline.nl2sql.llm import FakeLLM, LLMError, OllamaClient, OpenAICompatibleClient, make_client


class FakeHTTP:
    def __init__(self, responses):
        self.responses, self.requests = list(responses), []

    def __call__(self, url, payload, timeout=None, headers=None):
        self.requests.append((url, payload, headers))
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_ollama_chat_and_digest():
    http = FakeHTTP([{"message": {"content": '{"action": "sql"}'}, "model": "m", "prompt_eval_count": 10,
                      "eval_count": 5},
                     {"models": [{"name": "qwen", "digest": "sha256:abc"}]}])
    client = OllamaClient({"model": "qwen", "base_url": "http://x/"}, post=http, sleep=lambda s: None)
    reply = client.chat([{"role": "user", "content": "hi"}])
    assert reply.text == '{"action": "sql"}' and (reply.prompt_tokens, reply.completion_tokens) == (10, 5)
    url, payload, _ = http.requests[0]
    assert url == "http://x/api/chat" and payload["options"]["temperature"] == 0.0 and payload["format"] == "json"
    assert client.digest() == "sha256:abc"


def test_retries_then_gives_up():
    sleeps = []
    http = FakeHTTP([urllib.error.URLError("down"), {"message": {"content": "{}"}}])
    client = OllamaClient({"retries": 2}, post=http, sleep=sleeps.append)
    assert client.chat([]).text == "{}" and sleeps == [1]
    client = OllamaClient({"retries": 1}, post=FakeHTTP([TimeoutError(), TimeoutError()]), sleep=lambda s: None)
    with pytest.raises(LLMError, match="2 attempts"):
        client.chat([])
    assert OllamaClient({}, post=FakeHTTP([TimeoutError()] * 3), sleep=lambda s: None).digest() is None


def test_openai_compatible(monkeypatch):
    monkeypatch.setenv("LLM_KEY", "secret")
    http = FakeHTTP([{"choices": [{"message": {"content": "{}"}}], "usage": {"prompt_tokens": 3,
                                                                              "completion_tokens": 2}}])
    client = OpenAICompatibleClient({"base_url": "http://v", "api_key_env": "LLM_KEY"}, post=http)
    assert client.chat([]).prompt_tokens == 3 and client.digest() is None
    url, payload, headers = http.requests[0]
    assert url == "http://v/v1/chat/completions" and headers == {"Authorization": "Bearer secret"}


def test_make_client_and_fake():
    assert isinstance(make_client({"backend": "openai"}), OpenAICompatibleClient)
    assert isinstance(make_client({}), OllamaClient)
    with pytest.raises(ValueError, match="llm.backend"):
        make_client({"backend": "gpt"})
    fake = FakeLLM(["a"])
    assert fake.chat([{"role": "user", "content": "x"}]).text == "a"
    with pytest.raises(LLMError):
        fake.chat([])


def test_environment_overrides(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://ollama:11434/")
    monkeypatch.setenv("LLM_MODEL", "nsh-sql-ft:v2")
    client = make_client({"model": "qwen2.5-coder:7b"})
    assert (client.base_url, client.model) == ("http://ollama:11434", "nsh-sql-ft:v2")


def test_identity_token_for_a_private_cloud_run_service(monkeypatch):
    monkeypatch.setenv("LLM_AUTH", "gcp_id_token")
    monkeypatch.setenv("LLM_BASE_URL", "https://arp-llm-x.a.run.app")
    tokens, now = [], [0.0]
    http = FakeHTTP([{"message": {"content": "{}"}}] * 3)
    client = OllamaClient({}, post=http, token_fetcher=lambda aud: tokens.append(aud) or f"t{len(tokens)}",
                          clock=lambda: now[0])
    client.chat([])
    client.chat([])
    assert tokens == ["https://arp-llm-x.a.run.app"] and http.requests[1][2]["Authorization"] == "Bearer t1"
    now[0] = 46 * 60                                   # tokens are refreshed before they expire
    client.chat([])
    assert http.requests[2][2]["Authorization"] == "Bearer t2"


def test_unknown_auth_is_rejected():
    with pytest.raises(ValueError, match="llm.auth"):
        OllamaClient({"auth": "basic"})
