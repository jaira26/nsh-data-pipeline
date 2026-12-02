"""Redeploy after a promotion: start the deploy workflow (Hiral, §2.5) and wait for its result.

A promotion made by the retraining loop happens in the monitor-and-retrain workflow, not in the model
pipeline workflow that deploy.yml listens to, so the loop starts deploy.yml itself:

    POST /repos/{repo}/actions/workflows/deploy.yml/dispatches   {"ref": "main", "inputs": {...}}

GitHub runs workflow_dispatch events made with the job's GITHUB_TOKEN (permission `actions: write`);
no extra secret is needed. Without GITHUB_TOKEN / GITHUB_REPOSITORY (a local run) nothing is started.
"""
from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

API = "https://api.github.com"
POLL_SECONDS = 20


def github_request(method: str, url: str, token: str, payload: dict | None = None) -> tuple[int, dict]:
    """One GitHub REST call; returns (status, json body). HTTP errors are returned, not raised."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(url, data=data, method=method, headers={
        "Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = response.read()
            return response.status, json.loads(body) if body else {}
    except urllib.error.HTTPError as exc:
        return exc.code, {"message": exc.read().decode("utf-8", "replace")[:300]}


def dispatch_deploy(env: dict, workflow: str, inputs: dict | None = None, *,
                    request=github_request) -> dict:
    """Start the deploy workflow on the current branch. Returns {"status": ..., "detail": ..., "dispatched_at"}."""
    token, repo = env.get("GITHUB_TOKEN"), env.get("GITHUB_REPOSITORY")
    if not token or not repo:
        return {"status": "not_started", "detail": "local run: no GITHUB_TOKEN / GITHUB_REPOSITORY"}
    ref = env.get("GITHUB_REF_NAME") or "main"
    url = f"{env.get('GITHUB_API_URL', API)}/repos/{repo}/actions/workflows/{workflow}/dispatches"
    started = datetime.now(timezone.utc)
    status, body = request("POST", url, token, {"ref": ref, "inputs": inputs or {}})
    if status == 204:
        logger.info("Started %s on %s", workflow, ref)
        return {"status": "dispatched", "detail": f"{workflow} started on {ref}", "workflow": workflow,
                "ref": ref, "dispatched_at": started.isoformat()}
    detail = f"{workflow} could not be started (HTTP {status}): {body.get('message', '')}".strip()
    logger.error(detail)
    return {"status": "dispatch_failed", "detail": detail, "workflow": workflow}


def wait_for_deploy(env: dict, dispatched: dict, *, timeout_minutes: float = 20, request=github_request,
                    sleep=time.sleep, clock=time.monotonic) -> dict:
    """Follow the deploy run started by dispatch_deploy until it completes or the timeout passes.

    Returns the dispatch record updated with status succeeded | deploy_failed | timed_out and run_url.
    """
    if dispatched.get("status") != "dispatched":
        return dispatched
    url = (f"{env.get('GITHUB_API_URL', API)}/repos/{env['GITHUB_REPOSITORY']}/actions/workflows/"
           f"{dispatched['workflow']}/runs?event=workflow_dispatch&branch={dispatched['ref']}&per_page=10")
    since = datetime.fromisoformat(dispatched["dispatched_at"])
    deadline = clock() + timeout_minutes * 60
    while True:
        status, body = request("GET", url, env["GITHUB_TOKEN"])
        runs = [r for r in body.get("workflow_runs", []) if status == 200
                and datetime.fromisoformat(r["created_at"].replace("Z", "+00:00")) >= since.replace(microsecond=0)]
        run = min(runs, key=lambda r: r["created_at"]) if runs else None
        if run and run.get("status") == "completed":
            ok = run.get("conclusion") == "success"
            return {**dispatched, "status": "succeeded" if ok else "deploy_failed", "run_url": run.get("html_url"),
                    "conclusion": run.get("conclusion"),
                    "detail": f"deploy run {run.get('conclusion')}"}
        if clock() >= deadline:
            return {**dispatched, "status": "timed_out", "run_url": run.get("html_url") if run else None,
                    "detail": f"deploy run not finished after {timeout_minutes} minutes"}
        sleep(POLL_SECONDS)
