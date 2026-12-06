"""Smoke test of the reporting app on Cloud Run (final phase, Hiral): it opens the app and asks demo question 1.

deploy/ui_deploy.sh runs it on the candidate revision (no traffic yet) and again on the live URL:

    1 app      GET <app>/_stcore/health is "ok" and GET <app>/ serves the app page (cold start retried)
    2 ask      the app itself (Streamlit's AppTest, the same code as the image) runs against the live API with an
               ID token: the shell loads (who am I, catalog, templates), demo question 1 is typed into the ask box
               and Generate pressed; the answer must be status ok with rows, and the app must not raise

The app is private, so both calls need ID tokens: UI_ID_TOKEN (audience arp-ui) for the app and ID_TOKEN
(audience arp-api) for the API; both default to your gcloud login. Demo question 1 is params.yaml ->
deploy.demo.questions[0].

    python -m nsh_pipeline.deploy.ui_smoke --url https://arp-ui-... --api-url https://arp-api-... \
        --out reports/deploy/ui_smoke_candidate.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

from nsh_pipeline.config import load_params

APP_PAGE_MARKER = '<div id="root">'     # Streamlit's index.html; the app draws itself into it over a websocket


def _app():  # pragma: no cover - executed by AppTest from its source, not imported
    from nsh_pipeline.ui import views

    views.run()


def check_app(url: str, token: str | None, session=requests, retries: int = 5, wait: float = 3.0) -> list[dict]:
    """The app's health endpoint and page, retried while the revision starts."""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    checks = []
    for name, path, ok in (("app_health", "/_stcore/health", lambda r: r.text.strip() == "ok"),
                           ("app_page", "/", lambda r: APP_PAGE_MARKER in r.text)):
        detail = ""
        for attempt in range(retries):
            try:
                response = session.get(f"{url.rstrip('/')}{path}", headers=headers, timeout=30)
                passed = response.status_code == 200 and ok(response)
                detail = f"HTTP {response.status_code}"
            except requests.RequestException as error:
                passed, detail = False, type(error).__name__
            if passed or attempt == retries - 1:
                break
            time.sleep(wait)
        checks.append({"check": name, "passed": passed, "detail": detail})
    return checks


def ask_in_app(client, question: str, timeout: float = 300) -> dict:
    """Run the app with `client`, type the question, press Generate; returns the check."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_function(_app, default_timeout=timeout)
    at.session_state["api_client"] = client
    at.run()
    if at.exception:
        return {"check": "ask_in_app", "passed": False, "detail": f"the app failed to load: {at.exception[0].value}"}
    at.text_input(key="q").input(question)
    next(b for b in at.button if b.label == "Generate ▸").click().run()
    answer = at.session_state["answer"] if "answer" in at.session_state else {}
    status, rows = answer.get("status"), len(answer.get("rows") or [])
    passed = not at.exception and status == "ok" and rows > 0
    detail = f"status {status}, {rows} rows, {answer.get('latency_ms', 0)} ms"
    if at.exception:
        detail += f"; the app raised: {at.exception[0].value}"
    elif status != "ok":
        detail += f"; {answer.get('error') or answer.get('message') or ''}".rstrip("; ")
    return {"check": "ask_in_app", "passed": passed, "detail": detail, "question": question,
            "engine": answer.get("engine"), "model": answer.get("model")}


def smoke(url: str, api_url: str, question: str, ui_token: str | None, api_token: str | None, *,
          session=requests, client=None, retries: int = 5, ask_timeout: float = 300) -> dict:
    from nsh_pipeline.ui.client import ApiClient

    checks = check_app(url, ui_token, session=session, retries=retries)
    if all(c["passed"] for c in checks):
        if client is None:
            client = ApiClient(api_url, token=(lambda: api_token) if api_token else None, timeout=ask_timeout)
        checks.append(ask_in_app(client, question, timeout=ask_timeout))
    failed = [c for c in checks if not c["passed"]]
    return {"url": url, "api_url": api_url, "passed": not failed, "checks": checks,
            "reason": "; ".join(f"{c['check']}: {c['detail']}" for c in failed) or None}


def _gcloud_token() -> str | None:
    out = subprocess.run(["gcloud", "auth", "print-identity-token"], capture_output=True, text=True)
    return out.stdout.strip() or None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--url", required=True, help="the app (candidate tag URL or live URL)")
    parser.add_argument("--api-url", required=True, help="the live API the app calls")
    parser.add_argument("--question", default=None, help="default: deploy.demo.questions[0]")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    deploy = load_params(args.params)["deploy"]
    question = args.question or deploy["demo"]["questions"][0]
    ui_token = os.environ.get("UI_ID_TOKEN") or _gcloud_token()
    api_token = os.environ.get("ID_TOKEN") or ui_token
    result = smoke(args.url, args.api_url, question, ui_token, api_token,
                   retries=int(deploy["smoke_test"]["retries"]),
                   ask_timeout=float(deploy["ui"]["smoke_ask_timeout_seconds"]))
    text = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
