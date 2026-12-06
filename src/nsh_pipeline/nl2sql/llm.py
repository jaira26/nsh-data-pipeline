"""LLM clients. Local and Cloud Run: Ollama serving the quantized fine-tuned model. Also any OpenAI-compatible
server (vLLM, a Vertex AI endpoint). FakeLLM for tests: every test in this repo runs offline.

All clients are deterministic for the same input (temperature 0, fixed seed) so the same question gives the
same SQL, and retry transient HTTP errors with exponential backoff. LLM_BASE_URL and LLM_MODEL (environment)
override params.yaml -> llm, so Cloud Run can point at the deployed Ollama service and model version.
LLM_AUTH=gcp_id_token (or llm.auth) adds a Google identity token for that URL to every call: the Ollama service on
Cloud Run (arp-llm) is private, and the API's service account holds roles/run.invoker on it.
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
            "auth": "none"}
METADATA_TOKEN_URL = ("http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/"
                      "identity?audience={audience}")
TOKEN_TTL_S = 45 * 60   # Google ID tokens live one hour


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


def metadata_id_token(audience: str) -> str:  # pragma: no cover (only reachable on Google Cloud)
    request = urllib.request.Request(METADATA_TOKEN_URL.format(audience=audience),
                                     headers={"Metadata-Flavor": "Google"})
    with urllib.request.urlopen(request, timeout=5) as response:  # noqa: S310 (fixed metadata URL)
        return response.read().decode().strip()


class _HttpClient:
    def __init__(self, settings: dict, post: Callable = http_json, sleep: Callable = time.sleep,
                 token_fetcher: Callable = metadata_id_token, clock: Callable = time.monotonic):
        self.settings = {**DEFAULTS, **settings}
        self.model = os.environ.get("LLM_MODEL") or self.settings["model"]
        self.base_url = (os.environ.get("LLM_BASE_URL") or self.settings["base_url"]).rstrip("/")
        self.auth = os.environ.get("LLM_AUTH") or self.settings["auth"] or "none"
        if self.auth not in ("none", "gcp_id_token"):
            raise ValueError(f"Unknown llm.auth {self.auth!r}; expected none or gcp_id_token")
        self._post, self._sleep, self._fetch_token, self._clock = post, sleep, token_fetcher, clock
        self._token, self._token_at = None, 0.0

    def _auth_headers(self) -> dict:
        if self.auth != "gcp_id_token":
            return {}
        if self._token is None or self._clock() - self._token_at > TOKEN_TTL_S:
            self._token, self._token_at = self._fetch_token(self.base_url), self._clock()
        return {"Authorization": f"Bearer {self._token}"}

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
