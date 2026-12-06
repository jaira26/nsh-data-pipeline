"""The app's only way to the platform: HTTP calls to the Ask API (docs/api.md).

    ARP_API_URL set    talk to that API (Cloud Run: the arp-api service). The signed-in user's IAP header is
                       forwarded, so the API applies that user's role.
    ARP_API_URL unset  local development: the API is started in this process on a free port, from
                       params.yaml (ARP_PARAMS overrides the path), so one `streamlit run` is enough.
Local runs can view the app as another configured user (the top bar's Role menu): the client then sends
X-Dev-User, which the API honours only when it does not trust the IAP header (never on Cloud Run).
Tests pass their own session (FastAPI's TestClient has the same call shape as requests.Session).

The API on Cloud Run is private (roles/run.invoker), so a deployed app signs every call with a Google ID token
(Hiral, deploy/ui_deploy.sh):
    ARP_API_AUTH=google   an ID token for ARP_API_AUDIENCE (default "arp-api", the API's custom audience) from the
                          ambient credentials: on Cloud Run the app's service account arp-ui-run (metadata server);
                          on a laptop `gcloud auth print-identity-token` (your own login, if you may call the API)
    ARP_API_TOKEN         a fixed token instead (smoke tests); tokens last an hour
"""
from __future__ import annotations

import os
import socket
import subprocess
import threading
import time
from typing import Callable

import requests

IAP_HEADER = "X-Goog-Authenticated-User-Email"
DEV_USER_HEADER = "X-Dev-User"
DEFAULT_API_AUDIENCE = "arp-api"
TOKEN_MAX_AGE_SECONDS = 45 * 60      # Google ID tokens last 60 minutes; fetch a new one well before that


class ApiError(Exception):
    def __init__(self, status_code: int, detail: str):
        super().__init__(f"{status_code}: {detail}")
        self.status_code, self.detail = status_code, detail


class ApiClient:
    def __init__(self, base_url: str = "", session=None, identity: str | None = None, timeout: float = 120,
                 token: Callable[[], str] | None = None):
        self.base_url, self.timeout = base_url.rstrip("/"), timeout
        self.session = session or requests.Session()
        self.headers = {IAP_HEADER: identity} if identity else {}
        self.token = token                # the private API on Cloud Run: an ID token on every call
        # a network timeout for real HTTP; test sessions (in-process) take no timeout argument
        self.options = {"timeout": timeout} if isinstance(self.session, requests.Session) else {}

    def _call(self, method: str, path: str, json=None):
        headers = {**self.headers, "Authorization": f"Bearer {self.token()}"} if self.token else self.headers
        response = self.session.request(method, f"{self.base_url}{path}", json=json, headers=headers,
                                        **self.options)
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail")
            except ValueError:
                detail = response.text
            raise ApiError(response.status_code, detail if isinstance(detail, str) else str(detail))
        return None if response.status_code == 204 else response.json()

    def set_user(self, user_id: str | None) -> None:
        """View as another configured user (local runs only; the API ignores this behind IAP)."""
        if user_id:
            self.headers[DEV_USER_HEADER] = user_id
        else:
            self.headers.pop(DEV_USER_HEADER, None)

    def health(self) -> dict:
        return self._call("GET", "/health")

    def whoami(self) -> dict:
        return self._call("GET", "/whoami")

    def catalog(self) -> dict:
        return self._call("GET", "/catalog")

    def ask(self, question: str, history: list[dict] | None = None) -> dict:
        return self._call("POST", "/ask", {"question": question, "history": history or []})

    def feedback(self, request_id: str, rating: str, comment: str | None = None) -> dict:
        return self._call("POST", "/feedback", {"request_id": request_id, "rating": rating, "comment": comment})

    def templates(self) -> list[dict]:
        return self._call("GET", "/reports/templates")

    def reports(self) -> list[dict]:
        return self._call("GET", "/reports")

    def save_report(self, name: str, question: str, sql: str, chart: dict | None = None) -> dict:
        return self._call("POST", "/reports", {"name": name, "question": question, "sql": sql, "chart": chart})

    def run_report(self, report_id: str) -> dict:
        return self._call("POST", f"/reports/{report_id}/run")

    def schedule_report(self, report_id: str, schedule: dict | None) -> dict:
        return self._call("POST", f"/reports/{report_id}/schedule", schedule)

    def delete_report(self, report_id: str) -> None:
        return self._call("DELETE", f"/reports/{report_id}")

    def predict_schema(self) -> dict:
        return self._call("GET", "/predict/schema")

    def predict(self, instances: list[dict]) -> dict:
        return self._call("POST", "/predict", {"instances": instances})


def gcloud_id_token(audience: str | None = None) -> str:
    """Your own ID token from the gcloud CLI (a laptop with `gcloud auth login`); user logins take no audience."""
    del audience
    out = subprocess.run(["gcloud", "auth", "print-identity-token"], capture_output=True, text=True, check=True)
    return out.stdout.strip()


def google_id_token(audience: str) -> str:
    """An ID token for `audience` from the ambient credentials (Cloud Run: the metadata server), else gcloud."""
    import google.auth.exceptions
    import google.auth.transport.requests
    import google.oauth2.id_token

    try:
        return google.oauth2.id_token.fetch_id_token(google.auth.transport.requests.Request(), audience)
    except google.auth.exceptions.DefaultCredentialsError:
        return gcloud_id_token(audience)


class IdToken:
    """A callable that returns a valid ID token, fetching a new one when the cached one is 45 minutes old."""

    def __init__(self, audience: str, fetch: Callable[[str], str] = google_id_token,
                 clock: Callable[[], float] = time.monotonic, max_age: float = TOKEN_MAX_AGE_SECONDS):
        self.audience, self.fetch, self.clock, self.max_age = audience, fetch, clock, max_age
        self._token: tuple[str, float] | None = None

    def __call__(self) -> str:
        if self._token is None or self.clock() - self._token[1] > self.max_age:
            self._token = (self.fetch(self.audience), self.clock())
        return self._token[0]


def token_from_env(env=None) -> Callable[[], str] | None:
    """ARP_API_TOKEN (fixed) or ARP_API_AUTH=google (fetched); None for a local API without auth."""
    env = os.environ if env is None else env
    if env.get("ARP_API_TOKEN"):
        fixed = env["ARP_API_TOKEN"]
        return lambda: fixed
    auth = (env.get("ARP_API_AUTH") or "none").lower()
    if auth not in ("none", "google"):
        raise ValueError(f"ARP_API_AUTH must be none or google, not {auth!r}")
    return IdToken(env.get("ARP_API_AUDIENCE") or DEFAULT_API_AUDIENCE) if auth == "google" else None


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def start_local_api(params: dict, wait_seconds: float = 30) -> str:  # pragma: no cover - starts a server
    """Run the Ask API in a background thread on a free local port; return its base URL."""
    import uvicorn

    from nsh_pipeline.api.app import build_app

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(build_app(params), host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    url, deadline = f"http://127.0.0.1:{port}", time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        try:
            if requests.get(f"{url}/health", timeout=2).ok:
                return url
        except requests.ConnectionError:
            time.sleep(0.2)
    raise RuntimeError("The local Ask API did not start")
