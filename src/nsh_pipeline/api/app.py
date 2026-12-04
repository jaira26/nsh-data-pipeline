"""The Ask API (final phase, Het). Contract with examples: docs/api.md. Run locally:

    python -m nsh_pipeline.api.app --params params.yaml --port 8080

    POST /ask        question -> SQL, table, chart spec, summary (engine: Kalpan's, or a stand-in)
    POST /predict    swipe features -> denial probability and decision (production denial model)
    POST /feedback   thumbs up / down on an answer
    GET  /health     engine, data version, served denial model
    GET  /metrics    Prometheus metrics

Every request is tied to a user (auth.py) and writes one audit line (observability.py). Settings:
params.yaml -> api.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from nsh_pipeline.api.auth import AuthError, User, load_users, resolve_user
from nsh_pipeline.api.denial import load_denial_model
from nsh_pipeline.api.engine import EngineAnswer, answer_fields, load_engine, normalize_question
from nsh_pipeline.api.observability import AnswerCache, Metrics, audit_line
from nsh_pipeline.api.presentation import present
from nsh_pipeline.api.schemas import (
    AskRequest, AskResponse, FeedbackRequest, FeedbackResponse, HealthResponse, PredictRequest, PredictResponse,
)
from nsh_pipeline.config import load_params

logger = logging.getLogger(__name__)

DEFAULTS = {
    "engine": "golden",                 # fake | golden | nl2sql
    "trust_iap_header": False,          # true only behind Identity-Aware Proxy (Cloud Run)
    "dev_user": "analyst@example.com",  # identity for local runs (header ignored)
    "users": {"analyst@example.com": {"role": "internal"}},
    "cache_ttl_seconds": 3600,
    "cache_max_entries": 512,
    "max_rows": 1000,                   # rows sent to the app; row_count still reports all of them
    "predict_roles": ["internal"],      # roles that may see denial-risk scores
    "predict_max_instances": 1000,
    "denial_model_dir": None,           # set to serve a local model folder instead of the registry's production
    "denial_reports_dir": "reports/model",
    "denial_model_cache": None,
    "feedback_file": "data/api/feedback.jsonl",
    "data_version": None,               # default: the release tag in params.yaml -> dataset.url
}
_RELEASE_TAG = re.compile(r"/download/([^/]+)/")


def api_settings(params: dict) -> dict:
    """params.yaml -> api with defaults; the data version falls back to the dataset release tag."""
    settings = {**DEFAULTS, **(params.get("api") or {})}
    if not settings["data_version"]:
        match = _RELEASE_TAG.search((params.get("dataset") or {}).get("url") or "")
        settings["data_version"] = match.group(1) if match else None
    return settings


class FeedbackStore:
    """Thumbs up / down, one JSON line each (local file; Firestore on Cloud Run)."""

    def __init__(self, path):
        self.path = Path(path)

    def add(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def create_app(settings: dict, engine, denial_model=None, feedback_store=None) -> FastAPI:
    """The FastAPI app; engine, denial model and feedback store are injected (tests pass fakes)."""
    users = load_users(settings["users"])
    cache = AnswerCache(settings["cache_ttl_seconds"], settings["cache_max_entries"])
    metrics = Metrics()
    feedback_store = feedback_store or FeedbackStore(settings["feedback_file"])
    data_version = getattr(engine, "data_version", None) or settings.get("data_version")
    engine_name = getattr(engine, "name", type(engine).__name__)

    app = FastAPI(title="NSH Agentic Reporting Platform: Ask API", version="1.0")
    app.state.metrics, app.state.cache = metrics, cache

    def current_user(request: Request) -> User:
        try:
            return resolve_user(request.headers, users, trust_iap_header=settings["trust_iap_header"],
                                dev_user=settings["dev_user"])
        except AuthError as error:
            raise HTTPException(status_code=error.status_code, detail=error.detail) from None

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(engine=engine_name, data_version=data_version,
                              denial_model=denial_model.info() if denial_model else None)

    @app.get("/metrics")
    def prometheus_metrics() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.post("/ask", response_model=AskResponse, response_model_exclude_none=False)
    def ask(body: AskRequest, user: User = Depends(current_user)) -> AskResponse:
        start = time.perf_counter()
        key = None if body.history else (normalize_question(body.question), user.role, user.scope, engine_name,
                                         getattr(engine, "model_version", None), data_version)
        cached = cache.get(key) if key else None
        if cached is not None:
            response = cached.model_copy(update={"request_id": uuid.uuid4().hex, "cached": True,
                                                 "latency_ms": _ms(start)})
            metrics.cache_hits.inc()
        else:
            try:
                fields = answer_fields(engine.ask(body.question, user,
                                                  history=[turn.model_dump() for turn in body.history]))
            except Exception:  # an engine crash is a failed answer for the user, with the trace in the log
                logger.exception("Engine failed on /ask")
                fields = answer_fields(EngineAnswer(question=body.question, status="failed",
                                                    error="The engine failed; the error is logged."))
            rows = fields["rows"][: settings["max_rows"]]
            chart, summary = present(fields["columns"], rows, fields["row_count"]) if fields["status"] == "ok" \
                else ({"type": "none"}, None)
            response = AskResponse(
                request_id=fields["request_id"] or uuid.uuid4().hex, question=body.question, status=fields["status"],
                clarification=fields["clarification"], sql=fields["sql_executed"], columns=fields["columns"],
                rows=rows, row_count=fields["row_count"], truncated=fields["row_count"] > len(rows), chart=chart,
                summary=summary, model=fields["model"], model_digest=fields["model_digest"],
                prompt_version=fields["prompt_version"], data_version=data_version, latency_ms=_ms(start),
                reasons=fields["reasons"], error=fields["error"])
            if key and response.status == "ok":
                cache.put(key, response)
        metrics.ask_requests.labels(status=response.status).inc()
        metrics.ask_latency.observe(response.latency_ms / 1000)
        audit_line("ask", user, request_id=response.request_id, question=body.question, status=response.status,
                   sql_executed=response.sql, row_count=response.row_count, model=response.model,
                   prompt_version=response.prompt_version, latency_ms=response.latency_ms)
        return response

    @app.post("/predict", response_model=PredictResponse)
    def predict(body: PredictRequest, user: User = Depends(current_user)) -> PredictResponse:
        start, request_id = time.perf_counter(), uuid.uuid4().hex

        def refuse(status_code: int, outcome: str, detail: str):
            metrics.predict_requests.labels(outcome=outcome).inc()
            audit_line("predict", user, request_id=request_id, status=outcome, row_count=len(body.instances),
                       latency_ms=_ms(start))
            raise HTTPException(status_code=status_code, detail=detail)

        if user.role not in settings["predict_roles"]:
            refuse(403, "forbidden", "Denial-risk scores are not available for your role")
        if denial_model is None:
            refuse(503, "unavailable", "No production denial model is available")
        if len(body.instances) > settings["predict_max_instances"]:
            refuse(413, "too_large", f"At most {settings['predict_max_instances']} instances per request")
        predictions = denial_model.predict([instance.model_dump() for instance in body.instances])
        metrics.predict_requests.labels(outcome="ok").inc()
        metrics.predict_instances.inc(len(predictions))
        audit_line("predict", user, request_id=request_id, status="ok", row_count=len(predictions),
                   model=denial_model.version, latency_ms=_ms(start))
        return PredictResponse(model_version=denial_model.version, model_name=denial_model.model_name,
                               threshold=denial_model.threshold, predictions=predictions)

    @app.post("/feedback", response_model=FeedbackResponse)
    def feedback(body: FeedbackRequest, user: User = Depends(current_user)) -> FeedbackResponse:
        feedback_store.add({"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            "request_id": body.request_id, "user_id": user.user_id, "role": user.role,
                            "rating": body.rating, "comment": body.comment})
        metrics.feedback.labels(rating=body.rating).inc()
        audit_line("feedback", user, request_id=body.request_id, status=body.rating)
        return FeedbackResponse(request_id=body.request_id)

    return app


def build_app(params: dict) -> FastAPI:
    """The app for params.yaml: engine and denial model loaded from the configured sources."""
    settings = api_settings(params)
    return create_app(settings, load_engine(settings, params), load_denial_model(settings, params))


def main(argv=None) -> FastAPI:  # pragma: no cover - starts a server
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the Ask API.")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    app = build_app(load_params(args.params))
    uvicorn.run(app, host=args.host, port=args.port)
    return app


if __name__ == "__main__":  # pragma: no cover
    main()
