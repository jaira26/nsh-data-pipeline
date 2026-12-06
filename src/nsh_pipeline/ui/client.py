"""The app's only way to the platform: HTTP calls to the Ask API (docs/api.md).

    ARP_API_URL set    talk to that API (Cloud Run: the arp-api service). The signed-in user's IAP header is
                       forwarded, so the API applies that user's role.
    ARP_API_URL unset  local development: the API is started in this process on a free port, from
                       params.yaml (ARP_PARAMS overrides the path), so one `streamlit run` is enough.
Local runs can view the app as another configured user (the top bar's Role menu): the client then sends
X-Dev-User, which the API honours only when it does not trust the IAP header (never on Cloud Run).
Tests pass their own session (FastAPI's TestClient has the same call shape as requests.Session).
"""
from __future__ import annotations

import socket
import threading
import time

import requests

IAP_HEADER = "X-Goog-Authenticated-User-Email"
DEV_USER_HEADER = "X-Dev-User"


class ApiError(Exception):
    def __init__(self, status_code: int, detail: str):
        super().__init__(f"{status_code}: {detail}")
        self.status_code, self.detail = status_code, detail


class ApiClient:
    def __init__(self, base_url: str = "", session=None, identity: str | None = None, timeout: float = 120):
        self.base_url, self.timeout = base_url.rstrip("/"), timeout
        self.session = session or requests.Session()
        self.headers = {IAP_HEADER: identity} if identity else {}
        # a network timeout for real HTTP; test sessions (in-process) take no timeout argument
        self.options = {"timeout": timeout} if isinstance(self.session, requests.Session) else {}

    def _call(self, method: str, path: str, json=None):
        response = self.session.request(method, f"{self.base_url}{path}", json=json, headers=self.headers,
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
