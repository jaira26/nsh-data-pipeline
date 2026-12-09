"""The Ask API (final phase, Het). Contract with examples: docs/api.md. Run locally:

    python -m nsh_pipeline.api.app --params params.yaml --port 8080

    POST /ask                     question -> SQL, table, chart spec, summary (engine: Kalpan's, or a stand-in)
    GET  /reports/templates       the report types users start from (the MLR report first)
    GET  /reports, POST /reports  the user's saved reports; save one (question + the SQL that answered it)
    POST /reports/{id}/run        re-run a saved report's SQL on the current data (deterministic)
    POST /reports/{id}/schedule   email it daily / weekly / monthly (run by `reports run-due`)
    DELETE /reports/{id}
    POST /predict                 swipe features -> denial probability and decision (production denial model)
    GET  /predict/schema          the features /predict accepts and the categories the model knows
    POST /feedback                thumbs up / down on an answer
    GET  /whoami                  the signed-in user, role, client scope (and, locally, users to switch to)
    GET  /catalog                 governed views, metrics, glossary, source tables (the app's data awareness)
    GET  /health, GET /metrics

Every request is tied to a user (auth.py) and writes one audit line (observability.py). Settings:
params.yaml -> api.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from nsh_pipeline.api.auth import AuthError, User, load_users, resolve_user
from nsh_pipeline.api.catalog import build_catalog
from nsh_pipeline.api.denial import load_denial_model
from nsh_pipeline.api.engine import EngineAnswer, answer_fields, load_engine, normalize_question
from nsh_pipeline.api.observability import AnswerCache, Metrics, audit_line
from nsh_pipeline.api.presentation import present
from nsh_pipeline.api.provenance import (
    answer_definitions, answer_plan, checks_from_guard, confidence, pipeline_steps, sql_measures, sql_views,
)
from nsh_pipeline.api.reports import ReportStore, new_report, next_run, utc_now
from nsh_pipeline.api.schemas import (
    AskRequest, AskResponse, FeedbackRequest, FeedbackResponse, HealthResponse, PredictRequest, PredictResponse,
    PredictSchema, ReportTemplate, SavedReport, SaveReportRequest, Schedule, WhoAmI,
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
    "reports_file": "data/api/reports.json",
    "store_backend": "local",           # local files | firestore (Cloud Run; API_STORE_BACKEND overrides)
    "firestore_database": "(default)",
    "firestore_project": None,          # default: GCP_PROJECT_ID, else the credentials' project
    "report_templates": [],
    "data_version": None,               # default: the release tag in params.yaml -> dataset.url
}
_RELEASE_TAG = re.compile(r"/download/([^/]+)/")
ENGINE_FAILED = "The engine failed; the error is logged."


def api_settings(params: dict, env=None) -> dict:
    """params.yaml -> api with defaults; the data version falls back to the dataset release tag.

    API_ENGINE (set by deploy/llm_deploy.sh on Cloud Run once the LLM service passes its smoke test) overrides
    `api.engine`, so the same image serves golden or nl2sql without a rebuild.
    """
    env = os.environ if env is None else env
    settings = {**DEFAULTS, **(params.get("api") or {})}
    if env.get("API_ENGINE"):
        settings["engine"] = env["API_ENGINE"]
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


def default_stores(settings: dict, env=None):
    """(feedback store, report store): local files, or Firestore on Cloud Run.

    API_STORE_BACKEND (set by deploy/deploy.sh on Cloud Run) overrides `api.store_backend`.
    """
    env = os.environ if env is None else env
    backend = env.get("API_STORE_BACKEND") or settings.get("store_backend") or "local"
    if backend == "firestore":
        from nsh_pipeline.api.firestore import Firestore, FirestoreFeedbackStore, FirestoreReportStore

        client = Firestore(project=settings.get("firestore_project"),
                           database=settings.get("firestore_database") or "(default)")
        return FirestoreFeedbackStore(client), FirestoreReportStore(client)
    if backend != "local":
        raise ValueError(f"api.store_backend must be local or firestore, not {backend!r}")
    return FeedbackStore(settings["feedback_file"]), ReportStore(settings["reports_file"])


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


class Context:
    """What every response shares: data version, engine, and the semantic layer's views and metrics."""

    def __init__(self, settings: dict, engine, catalog: dict | None = None):
        catalog = catalog or {}
        self.data_version = settings.get("data_version") or getattr(engine, "data_version", None)
        self.engine_name = getattr(engine, "name", None) or settings.get("engine")
        as_of = getattr(engine, "as_of", None)
        self.data_as_of = (as_of.isoformat() if hasattr(as_of, "isoformat") else as_of) or catalog.get("data_as_of")
        self.governed = {v["name"] for v in catalog.get("views") or []} or None
        self.metrics = {m["name"]: m for m in catalog.get("metrics") or []}
        self.catalog = catalog
        self.layer = getattr(engine, "layer", None)  # the semantic layer, for the plan of engines without one


def build_response(answer, question: str, start: float, settings: dict, context: Context,
                   role: str = "internal") -> AskResponse:
    """The /ask response for an engine answer: rows capped; chart, checked summary and provenance."""
    fields = answer_fields(answer)
    status = fields["status"]
    rows = fields["rows"][: settings["max_rows"]]
    chart, summary = present(fields["columns"], rows, fields["row_count"]) if status == "ok" \
        else ({"type": "none"}, None)
    guard = fields["guard"] or {}
    checks = checks_from_guard(fields["guard"], role, status)
    suppressed = int(guard.get("suppressed_rows") or 0)
    truncated = fields["truncated"] or fields["row_count"] > len(rows)
    source_sql = fields["sql_generated"] or fields["sql_executed"]
    level, reasons = confidence({**fields, "truncated": truncated}, checks, suppressed)
    plan = answer_plan(fields["intent"], source_sql, context.layer)
    return AskResponse(
        request_id=fields["request_id"] or uuid.uuid4().hex, question=question, status=status,
        clarification=fields["clarification"], sql=fields["sql_executed"], columns=fields["columns"], rows=rows,
        row_count=fields["row_count"], truncated=truncated, chart=chart, summary=summary,
        model=fields["model"], model_digest=fields["model_digest"], prompt_version=fields["prompt_version"],
        data_version=context.data_version, latency_ms=_ms(start), reasons=fields["reasons"], error=fields["error"],
        engine=context.engine_name, data_as_of=context.data_as_of, views=sql_views(source_sql, context.governed),
        measures=sql_measures(source_sql, fields["columns"], context.metrics) if status == "ok" else [],
        checks=checks, notes=list(guard.get("notes") or []), suppressed_rows=suppressed,
        attempts=int(fields["attempts"] or 0), steps=pipeline_steps(fields, checks), confidence=level,
        confidence_reasons=reasons, trace=fields["steps"], plan=plan,
        definitions=answer_definitions(fields["definitions"], plan, question, context.layer))


def run_saved_sql(engine, report: dict, user) -> object:
    """Re-run a saved report: its SQL through the engine's validated run_sql, else (no run_sql) the question."""
    try:
        if hasattr(engine, "run_sql"):
            return engine.run_sql(report["sql"], user, question=report["question"])
        return engine.ask(report["question"], user)
    except Exception:  # a crash is a failed run for the user, with the trace in the log
        logger.exception("Engine failed re-running report %s", report.get("id"))
        return EngineAnswer(question=report["question"], status="failed", error=ENGINE_FAILED)


def build_runner(settings: dict, engine):
    """run_report(report) -> /ask-shaped dict, as the report's owner (for scheduled runs)."""
    users = load_users(settings["users"])
    context = Context(settings, engine)

    def run_report(report: dict) -> dict:
        owner = users.get(report["owner"])
        if owner is None:
            return {"status": "refused", "reasons": [f"{report['owner']} no longer has a role"]}
        answer = run_saved_sql(engine, report, owner)
        return build_response(answer, report["question"], time.perf_counter(), settings, context,
                              owner.role).model_dump()

    return run_report


def _saved(report: dict) -> SavedReport:
    schedule = report.get("schedule")
    since = datetime.fromisoformat(report.get("last_run_at") or (schedule or {}).get("since") or report["created_at"])
    upcoming = next_run(schedule, max(since, utc_now())).isoformat(timespec="seconds") if schedule else None
    return SavedReport(**{k: v for k, v in report.items() if k in SavedReport.model_fields}, next_run_at=upcoming)


def create_app(settings: dict, engine, denial_model=None, feedback_store=None, report_store=None,
               catalog: dict | None = None) -> FastAPI:
    """The FastAPI app; engine, denial model, stores and catalog are injected (tests pass fakes)."""
    users = load_users(settings["users"])
    cache = AnswerCache(settings["cache_ttl_seconds"], settings["cache_max_entries"])
    metrics = Metrics()
    if feedback_store is None or report_store is None:
        default_feedback, default_reports = default_stores(settings)
        feedback_store = feedback_store or default_feedback
        report_store = report_store or default_reports
    templates = [ReportTemplate(**t) for t in settings.get("report_templates") or []]
    if catalog is None:  # semantic layer only (no warehouse): what tests and a bare API get
        catalog = build_catalog({}, settings.get("report_templates") or [], info={})
    context = Context(settings, engine, catalog)
    data_version, engine_name = context.data_version, context.engine_name

    app = FastAPI(title="NSH Agentic Reporting Platform: Ask API", version="1.1")
    app.state.metrics, app.state.cache, app.state.reports = metrics, cache, report_store

    def current_user(request: Request) -> User:
        try:
            return resolve_user(request.headers, users, trust_iap_header=settings["trust_iap_header"],
                                dev_user=settings["dev_user"])
        except AuthError as error:
            raise HTTPException(status_code=error.status_code, detail=error.detail) from None

    def finish(response: AskResponse, user: User, event: str, question: str) -> AskResponse:
        metrics.ask_requests.labels(status=response.status).inc()
        metrics.ask_latency.observe(response.latency_ms / 1000)
        audit_line(event, user, request_id=response.request_id, question=question, status=response.status,
                   sql_executed=response.sql, row_count=response.row_count, model=response.model,
                   prompt_version=response.prompt_version, latency_ms=response.latency_ms)
        return response

    def owned_report(report_id: str, user: User) -> dict:
        report = report_store.get(report_id)
        if report is None or report["owner"] != user.user_id:  # someone else's report does not exist for you
            raise HTTPException(status_code=404, detail="Report not found")
        return report

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(engine=engine_name, data_version=data_version, data_as_of=context.data_as_of,
                              denial_model=denial_model.info() if denial_model else None)

    @app.get("/metrics")
    def prometheus_metrics() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/whoami", response_model=WhoAmI)
    def whoami(user: User = Depends(current_user)) -> WhoAmI:
        total = catalog.get("clients_total")
        switchable = [] if settings["trust_iap_header"] else [
            {"user_id": u.user_id, "role": u.role, "clients": len(u.client_ids)} for u in users.values()]
        return WhoAmI(user_id=user.user_id, role=user.role, client_ids=list(user.client_ids),
                      can_predict=user.role in settings["predict_roles"], clients_total=total,
                      clients_visible=total if user.role == "internal" else len(user.client_ids),
                      switchable_users=switchable)

    @app.get("/catalog")
    def get_catalog(user: User = Depends(current_user)) -> dict:
        return catalog

    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest, user: User = Depends(current_user)) -> AskResponse:
        start = time.perf_counter()
        key = None if body.history else (normalize_question(body.question), user.role, user.scope, engine_name,
                                         getattr(engine, "model_version", None), data_version)
        cached = cache.get(key) if key else None
        if cached is not None:
            metrics.cache_hits.inc()
            response = cached.model_copy(update={"request_id": uuid.uuid4().hex, "cached": True,
                                                 "latency_ms": _ms(start)})
            return finish(response, user, "ask", body.question)
        try:
            answer = engine.ask(body.question, user, history=[turn.model_dump() for turn in body.history])
        except Exception:  # an engine crash is a failed answer for the user, with the trace in the log
            logger.exception("Engine failed on /ask")
            answer = EngineAnswer(question=body.question, status="failed", error=ENGINE_FAILED)
        response = build_response(answer, body.question, start, settings, context, user.role)
        if key and response.status == "ok":
            cache.put(key, response)
        return finish(response, user, "ask", body.question)

    @app.get("/reports/templates", response_model=list[ReportTemplate])
    def report_templates(user: User = Depends(current_user)) -> list[ReportTemplate]:
        return templates

    @app.get("/reports", response_model=list[SavedReport])
    def list_reports(user: User = Depends(current_user)) -> list[SavedReport]:
        reports = sorted(report_store.list(owner=user.user_id), key=lambda r: r["created_at"], reverse=True)
        return [_saved(r) for r in reports]

    @app.post("/reports", response_model=SavedReport, status_code=201)
    def save_report(body: SaveReportRequest, user: User = Depends(current_user)) -> SavedReport:
        report = new_report(user.user_id, user.role, body.name, body.question, body.sql,
                            body.chart.model_dump() if body.chart else None)
        report_store.save(report)
        audit_line("report_save", user, request_id=report["id"], question=body.question, status="saved",
                   sql_executed=body.sql)
        return _saved(report)

    @app.post("/reports/{report_id}/run", response_model=AskResponse)
    def run_report(report_id: str, user: User = Depends(current_user)) -> AskResponse:
        report, start = owned_report(report_id, user), time.perf_counter()
        response = build_response(run_saved_sql(engine, report, user), report["question"], start, settings,
                                  context, user.role)
        report_store.save({**report, "last_run_at": utc_now().isoformat(timespec="seconds"),
                           "last_status": response.status})
        return finish(response, user, "report_run", report["question"])

    @app.post("/reports/{report_id}/schedule", response_model=SavedReport)
    def schedule_report(report_id: str, body: Schedule | None = None,
                        user: User = Depends(current_user)) -> SavedReport:
        report = owned_report(report_id, user)
        schedule = {**body.model_dump(), "since": utc_now().isoformat(timespec="seconds")} if body else None
        report = report_store.save({**report, "schedule": schedule})
        audit_line("report_schedule", user, request_id=report_id, status=body.frequency if body else "unscheduled")
        return _saved(report)

    @app.delete("/reports/{report_id}", status_code=204)
    def delete_report(report_id: str, user: User = Depends(current_user)) -> Response:
        owned_report(report_id, user)
        report_store.delete(report_id)
        audit_line("report_delete", user, request_id=report_id, status="deleted")
        return Response(status_code=204)

    def require_predict(user: User, request_id: str, start: float, instances: int = 0):
        def refuse(status_code: int, outcome: str, detail: str):
            metrics.predict_requests.labels(outcome=outcome).inc()
            audit_line("predict", user, request_id=request_id, status=outcome, row_count=instances,
                       latency_ms=_ms(start))
            raise HTTPException(status_code=status_code, detail=detail)

        if user.role not in settings["predict_roles"]:
            refuse(403, "forbidden", "Denial-risk scores are not available for your role")
        if denial_model is None:
            refuse(503, "unavailable", "No production denial model is available")
        if instances > settings["predict_max_instances"]:
            refuse(413, "too_large", f"At most {settings['predict_max_instances']} instances per request")

    @app.get("/predict/schema", response_model=PredictSchema)
    def predict_schema(user: User = Depends(current_user)) -> PredictSchema:
        require_predict(user, uuid.uuid4().hex, time.perf_counter())
        return PredictSchema(**denial_model.schema())

    @app.post("/predict", response_model=PredictResponse)
    def predict(body: PredictRequest, user: User = Depends(current_user)) -> PredictResponse:
        start, request_id = time.perf_counter(), uuid.uuid4().hex
        require_predict(user, request_id, start, len(body.instances))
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
    catalog = build_catalog(params, settings.get("report_templates") or [])
    return create_app(settings, load_engine(settings, params), load_denial_model(settings, params), catalog=catalog)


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
