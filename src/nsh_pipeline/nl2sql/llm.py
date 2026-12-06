"""LLM clients. Local and Cloud Run: Ollama serving the quantized fine-tuned model. Also any OpenAI-compatible
server (vLLM, a Vertex AI endpoint). FakeLLM for tests: every test in this repo runs offline.

All clients are deterministic for the same input (temperature 0, fixed seed) so the same question gives the
same SQL, and retry transient HTTP errors with exponential backoff. LLM_BASE_URL and LLM_MODEL (environment)
override params.yaml -> llm, so Cloud Run can point at the deployed Ollama service and model version.

`llm.auth: google` (or LLM_AUTH=google) sends a Google ID token for the base URL with every request: the Ollama
service `arp-llm` on Cloud Run accepts only authenticated callers (the API's service account has run.invoker on
it), so nothing is public. On Cloud Run the token comes from the metadata server; no key file is involved. The
token's audience is `llm.audience` (LLM_AUDIENCE; deploy sets the custom audience "arp-llm") or the base URL.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Protocol

DEFAULTS = {"backend": "ollama", "base_url": "http://localhost:11434", "model": "qwen2.5-coder:1.5b",
            "temperature": 0.0, "seed": 42, "max_tokens": 512, "timeout_s": 120, "retries": 2, "api_key_env": None,
            "auth": None, "audience": None}
ID_TOKEN_TTL_S = 45 * 60   # Google ID tokens last an hour; fetch a new one well before that


class LLMError(RuntimeError):
    pass


@dataclass
class LLMReply:
    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0


class LLMClient(Protocol):
    model: str

    def chat(self, messages: list[dict]) -> LLMReply: ...

    def digest(self) -> str | None: ...


def http_json(url: str, payload: dict | None = None, *, timeout: float = 60, headers: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=data, method="GET" if payload is None else "POST",
                                     headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 (configured URL)
        return json.loads(response.read().decode())


def google_id_token(audience: str) -> str:
    """An ID token for `audience` from the ambient Google credentials (Cloud Run: the metadata server)."""
    import google.auth.transport.requests
    import google.oauth2.id_token

    return google.oauth2.id_token.fetch_id_token(google.auth.transport.requests.Request(), audience)


class _HttpClient:
    def __init__(self, settings: dict, post: Callable = http_json, sleep: Callable = time.sleep,
                 token_fetcher: Callable[[str], str] = google_id_token, clock: Callable[[], float] = time.monotonic):
        self.settings = {**DEFAULTS, **settings}
        self.model = os.environ.get("LLM_MODEL") or self.settings["model"]
        self.base_url = (os.environ.get("LLM_BASE_URL") or self.settings["base_url"]).rstrip("/")
        self.auth = (os.environ.get("LLM_AUTH") or self.settings.get("auth") or "none").lower()
        if self.auth not in ("none", "google"):
            raise ValueError(f"llm.auth must be none or google, not {self.auth!r}")
        self._post, self._sleep = post, sleep
        self.audience = os.environ.get("LLM_AUDIENCE") or self.settings.get("audience") or self.base_url
        self._fetch_token, self._clock = token_fetcher, clock
        self._token: tuple[str, float] | None = None   # (token, fetched at)

    def _auth_headers(self) -> dict:
        if self.auth != "google":
            return {}
        if self._token is None or self._clock() - self._token[1] > ID_TOKEN_TTL_S:
            try:
                self._token = (self._fetch_token(self.audience), self._clock())
            except Exception as exc:  # no credentials, metadata server down: a clear error, not a 401 later
                raise LLMError(f"could not get a Google ID token for {self.base_url}: {exc}") from exc
        return {"Authorization": f"Bearer {self._token[0]}"}

    def _call(self, path: str, payload: dict | None, headers: dict | None = None) -> dict:
        retries = int(self.settings["retries"])
        headers = {**self._auth_headers(), **(headers or {})}
        for attempt in range(retries + 1):
            try:
                return self._post(self.base_url + path, payload, timeout=self.settings["timeout_s"], headers=headers)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if attempt == retries:
                    raise LLMError(f"{self.base_url}{path} failed after {retries + 1} attempts: {exc}") from exc
                self._sleep(2 ** attempt)
        raise LLMError("unreachable")  # pragma: no cover


class OllamaClient(_HttpClient):
    def chat(self, messages: list[dict]) -> LLMReply:
        start = time.perf_counter()
        options = {"temperature": self.settings["temperature"], "seed": self.settings["seed"],
                   "num_predict": self.settings["max_tokens"]}
        body = self._call("/api/chat", {"model": self.model, "messages": messages, "stream": False,
                                        "format": "json", "options": options})
        return LLMReply(text=body["message"]["content"], model=body.get("model", self.model),
                        prompt_tokens=int(body.get("prompt_eval_count") or 0),
                        completion_tokens=int(body.get("eval_count") or 0),
                        seconds=round(time.perf_counter() - start, 3))

    def digest(self) -> str | None:
        try:
            tags = self._call("/api/tags", None)
        except LLMError:
            return None
        for model in tags.get("models", []):
            if model.get("name") == self.model or model.get("model") == self.model:
                return model.get("digest")
        return None


class OpenAICompatibleClient(_HttpClient):
    def _headers(self) -> dict:
        env = self.settings.get("api_key_env")
        key = os.environ.get(env) if env else None
        return {"Authorization": f"Bearer {key}"} if key else {}

    def chat(self, messages: list[dict]) -> LLMReply:
        start = time.perf_counter()
        body = self._call("/v1/chat/completions", {
            "model": self.model, "messages": messages, "temperature": self.settings["temperature"],
            "seed": self.settings["seed"], "max_tokens": self.settings["max_tokens"],
            "response_format": {"type": "json_object"}}, self._headers())
        usage = body.get("usage") or {}
        return LLMReply(text=body["choices"][0]["message"]["content"], model=body.get("model", self.model),
                        prompt_tokens=int(usage.get("prompt_tokens") or 0),
                        completion_tokens=int(usage.get("completion_tokens") or 0),
                        seconds=round(time.perf_counter() - start, 3))

    def digest(self) -> str | None:
        return None


class FakeLLM:
    """Replies from a list (in order) or a function of the messages; records every call."""

    def __init__(self, replies, model: str = "fake-llm"):
        self.replies, self.model, self.calls = replies, model, []

    def chat(self, messages: list[dict]) -> LLMReply:
        self.calls.append(messages)
        if callable(self.replies):
            text = self.replies(messages)
        else:
            if len(self.calls) > len(self.replies):
                raise LLMError("FakeLLM ran out of replies")
            text = self.replies[len(self.calls) - 1]
        text = text if isinstance(text, str) else json.dumps(text)
        return LLMReply(text=text, model=self.model, prompt_tokens=sum(len(m["content"]) // 4 for m in messages),
                        completion_tokens=len(text) // 4)

    def digest(self) -> str | None:
        return "sha256:fake"


BACKENDS = {"ollama": OllamaClient, "openai": OpenAICompatibleClient}


def make_client(settings: dict) -> LLMClient:
    """The client named by params.yaml -> llm.backend (ollama | openai)."""
    backend = (settings or {}).get("backend", DEFAULTS["backend"])
    if backend not in BACKENDS:
        raise ValueError(f"Unknown llm.backend {backend!r}; expected one of {sorted(BACKENDS)}")
    return BACKENDS[backend](settings or {})
