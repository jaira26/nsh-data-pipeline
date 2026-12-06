"""Smoke test a deployed revision: /health names the expected model, /predict scores one known swipe, and /ask
answers one golden question from the warehouse (deploy.smoke_test.ask_question).

    ID_TOKEN=$(gcloud auth print-identity-token) python -m nsh_pipeline.deploy.smoke \
        --url https://candidate---arp-api-....run.app --expect-version v20261204-182504-fa01231 --out smoke.json

The token is read from the ID_TOKEN environment variable, never from the command line, so it does not show up
in process lists or CI logs. Exit code 0 = passed, 1 = failed; smoke.json holds every check and the reasons.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from nsh_pipeline.config import load_params

# One synthetic swipe with exactly the model's FEATURE_COLUMNS (docs/api.md). No identifiers.
SAMPLE_SWIPE = {"amount_usd": 120.0, "plan_deductible": 3000.0, "tenure_days": 90, "prior_denials_90d": 1,
                "service_month": 6, "service_category": "Dental", "coverage_tier": "EE", "carrier": "Aetna",
                "age_band": "26-34", "group_size_bucket": "10-24", "state": "CA", "is_debit_card": True}


def http_json(method: str, url: str, body: dict | None = None, token: str | None = None, timeout: float = 30):
    """(status, parsed JSON or None, latency in ms). Network errors raise OSError."""
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status, raw = response.status, response.read()
    except urllib.error.HTTPError as error:
        status, raw = error.code, error.read()
    latency = round((time.perf_counter() - start) * 1000, 1)
    try:
        parsed = json.loads(raw) if raw else None
    except ValueError:
        parsed = None
    return status, parsed, latency


def smoke_test(url: str, expected_version: str, *, token: str | None = None, retries: int = 5,
               max_latency_ms: float = 3000, wait_seconds: float = 3, http=http_json, sleep=time.sleep,
               ask_question: str | None = None, ask_timeout: float = 30, expect_engine: str | None = None) -> dict:
    """Run the checks; return {"passed", "checks", "reasons", ...}. Never raises.

    expect_engine: /health and /ask must name this engine (llm_deploy.sh: nl2sql), so an image that ignores
    API_ENGINE and answers with the golden stand-in fails instead of passing.
    """
    url = url.rstrip("/")
    checks, reasons = {}, []

    health, status = None, None
    for attempt in range(1, retries + 1):  # the first request may hit a cold start
        try:
            status, health, _ = http("GET", f"{url}/health", None, token)
        except OSError as error:
            status, health = None, None
            reasons_last = f"/health unreachable: {error}"
        else:
            reasons_last = f"/health answered {status}"
            if status == 200:
                break
        if attempt < retries:
            sleep(wait_seconds)
    checks["health"] = status == 200 and (health or {}).get("status") == "ok"
    if not checks["health"]:
        reasons.append(reasons_last if status != 200 else f"/health status is {(health or {}).get('status')!r}")
    served = ((health or {}).get("denial_model") or {}).get("version")
    checks["model_version"] = served == expected_version
    if not checks["model_version"]:
        reasons.append(f"serves model {served!r}, expected {expected_version!r}")
    if expect_engine:
        engine = (health or {}).get("engine")
        checks["engine"] = engine == expect_engine
        if not checks["engine"]:
            reasons.append(f"/health names engine {engine!r}, expected {expect_engine!r} (an image older than "
                           "API_ENGINE ignores it: deploy arp-api from main first)")

    latency = None
    try:
        status, body, latency = http("POST", f"{url}/predict", {"instances": [SAMPLE_SWIPE]}, token)
        predictions = (body or {}).get("predictions") or []
        probability = predictions[0].get("denial_probability") if len(predictions) == 1 else None
        checks["predict"] = (status == 200 and isinstance(probability, (int, float)) and 0 <= probability <= 1
                             and body.get("model_version") == expected_version)
        if not checks["predict"]:
            reasons.append(f"/predict answered {status} with {json.dumps(body)[:200]}")
    except OSError as error:
        checks["predict"] = False
        reasons.append(f"/predict unreachable: {error}")
    checks["latency"] = latency is not None and latency <= max_latency_ms
    if latency is not None and not checks["latency"]:
        reasons.append(f"/predict took {latency} ms > {max_latency_ms} ms")

    ask_latency = None
    if ask_question:  # the semantic layer, the guard and the warehouse are all in the image and agree
        try:
            status, body, ask_latency = http("POST", f"{url}/ask", {"question": ask_question}, token,
                                             timeout=ask_timeout)
            answer = body or {}
            checks["ask"] = status == 200 and answer.get("status") == "ok" and answer.get("row_count", 0) > 0
            if expect_engine and answer.get("engine") != expect_engine:
                checks["ask"] = False
                reasons.append(f"/ask was answered by engine {answer.get('engine')!r}, expected {expect_engine!r}")
            if not checks["ask"]:
                reasons.append(f"/ask answered {status}: status {answer.get('status')!r}, "
                               f"reasons {answer.get('reasons')}")
        except OSError as error:
            checks["ask"] = False
            reasons.append(f"/ask unreachable: {error}")

    return {"url": url, "expected_version": expected_version, "passed": all(checks.values()),
            "checks": checks, "reasons": reasons, "predict_latency_ms": latency, "ask_latency_ms": ask_latency}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Smoke test a deployed arp-api revision.")
    parser.add_argument("--url", required=True)
    parser.add_argument("--expect-version", required=True)
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--out", default=None, help="write the result JSON here")
    parser.add_argument("--expect-engine", default=None, help="/health and /ask must name this engine (nl2sql)")
    parser.add_argument("--ask-timeout", type=float, default=None,
                        help="seconds for /ask (default deploy.smoke_test.ask_timeout_seconds; the LLM on CPU is slow)")
    args = parser.parse_args(argv)
    settings = (load_params(args.params).get("deploy") or {}).get("smoke_test") or {}
    result = smoke_test(args.url, args.expect_version, token=os.environ.get("ID_TOKEN"),
                        retries=settings.get("retries", 5), max_latency_ms=settings.get("max_latency_ms", 3000),
                        ask_question=settings.get("ask_question"),
                        ask_timeout=args.ask_timeout or settings.get("ask_timeout_seconds", 30),
                        expect_engine=args.expect_engine)
    text = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if result["passed"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
