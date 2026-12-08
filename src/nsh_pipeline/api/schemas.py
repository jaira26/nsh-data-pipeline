"""Request and response bodies of the Ask API (task assigner section 4.4). Examples: docs/api.md.

The /ask response carries the engine's answer (Kalpan's `Answer`, section 4.2) plus what the API adds:
a chart spec and a summary computed from the result, whether it came from the cache, and the data version.
/predict accepts exactly the denial model's FEATURE_COLUMNS: any other field (a member name, an id) is
rejected, so a risk score can never be returned next to a member's identity.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

AnswerStatus = Literal["ok", "clarify", "refused", "failed"]
ChartType = Literal["none", "metric", "bar", "grouped_bar", "line", "table"]


class Turn(BaseModel):
    """One earlier turn of the conversation (used to answer a clarifying question)."""
    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant"]
    content: str = Field(max_length=2000)


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=1000)
    history: list[Turn] = Field(default_factory=list, max_length=10)


class ChartSpec(BaseModel):
    """What the app should draw: the chart type and which result columns go on each axis."""
    type: ChartType
    x: str | None = None
    y: list[str] = Field(default_factory=list)
    title: str | None = None


class Check(BaseModel):
    """One guard check, as a pill: passed, applied (a rewrite, e.g. the tenant filter), warning or blocked."""
    rule_id: str
    label: str
    status: Literal["passed", "applied", "warning", "blocked"]
    detail: str | None = None


class Step(BaseModel):
    """One pipeline step: Understand, Plan, Generate SQL, Validate, Execute, Visualize, Narrate."""
    name: str
    status: Literal["done", "stopped", "failed", "skipped"]
    ms: float | None = None


class TraceStep(BaseModel):
    """One thing the engine did, in order (Kalpan's Answer.steps): understand, generate, repair, validate, execute.
    A step can repeat: a repaired answer has generate, validate, repair, generate, validate, execute."""
    step: str
    status: str
    ms: float | None = None
    detail: dict[str, Any] = Field(default_factory=dict)


class Plan(BaseModel):
    """What the executed SQL does, read from the SQL itself (nl2sql/plan.py), never from the model's words."""
    views: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)
    dimensions: list[str] = Field(default_factory=list)
    filters: list[str] = Field(default_factory=list)
    time_range: dict[str, Any] | None = None
    order_by: list[str] = Field(default_factory=list)
    limit: int | None = None


class Measure(BaseModel):
    """A computed output column and the SQL expression behind it (semantic-layer label when it is a metric)."""
    column: str
    expression: str
    label: str | None = None
    unit: str | None = None


class AskResponse(BaseModel):
    request_id: str
    question: str
    status: AnswerStatus
    clarification: str | None = None
    sql: str | None = None                        # the SQL that was executed (validated), if any
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)
    row_count: int = 0                            # rows the query returned (rows may be truncated to max_rows)
    truncated: bool = False
    chart: ChartSpec = ChartSpec(type="none")
    summary: str | None = None                    # written from the computed numbers only, never by the LLM
    model: str | None = None
    model_digest: str | None = None
    prompt_version: str | None = None
    data_version: str | None = None
    latency_ms: float = 0.0
    cached: bool = False
    reasons: list[str] = Field(default_factory=list)
    error: str | None = None
    # provenance (api/provenance.py): read from the SQL and the guard, never from the LLM
    engine: str | None = None
    data_as_of: str | None = None
    views: list[str] = Field(default_factory=list)
    measures: list[Measure] = Field(default_factory=list)
    checks: list[Check] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)  # guard warnings shown next to an ok answer
    suppressed_rows: int = 0                        # small-cell rows hidden by the guard
    attempts: int = 0
    steps: list[Step] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] | None = None   # a fixed rule on the checks (decision 147)
    confidence_reasons: list[str] = Field(default_factory=list)
    # how the answer got here (the app's "How it got here" panel): the engine's own steps, the plan of the SQL
    # and the semantic-layer definitions it used. Empty for engines that do not report them.
    trace: list[TraceStep] = Field(default_factory=list)
    plan: Plan | None = None
    definitions: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(min_length=1, max_length=64)
    rating: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=500)


class FeedbackResponse(BaseModel):
    status: Literal["recorded"] = "recorded"
    request_id: str


class DenialFeatures(BaseModel):
    """One swipe, described by the denial model's FEATURE_COLUMNS (modeling/dataset.py) and nothing else."""
    model_config = ConfigDict(extra="forbid")
    amount_usd: float
    plan_deductible: float
    tenure_days: int
    prior_denials_90d: int = Field(ge=0)
    service_month: int = Field(ge=1, le=12)
    service_category: str
    coverage_tier: str
    carrier: str
    age_band: str
    group_size_bucket: str
    state: str
    is_debit_card: bool


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    instances: list[DenialFeatures] = Field(min_length=1)


class Prediction(BaseModel):
    denial_probability: float
    predicted_denied: bool


class PredictResponse(BaseModel):
    model_version: str
    model_name: str | None = None
    threshold: float
    predictions: list[Prediction]


class PredictSchema(BaseModel):
    """What /predict accepts: numeric features and, per categorical feature, the values the model knows."""
    model_version: str
    threshold: float
    numeric: list[str]
    categorical: dict[str, list[str]]


class ReportTemplate(BaseModel):
    name: str
    domain: str | None = None
    question: str


class Schedule(BaseModel):
    model_config = ConfigDict(extra="forbid")
    frequency: Literal["daily", "weekly", "monthly"]
    hour_utc: int = Field(default=7, ge=0, le=23)
    weekday: int = Field(default=0, ge=0, le=6)        # weekly: 0 = Monday
    day: int = Field(default=1, ge=1, le=28)           # monthly: day of the month
    recipients: list[str] = Field(default_factory=list, max_length=20)


class SaveReportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=120)
    question: str = Field(min_length=1, max_length=1000)
    sql: str = Field(min_length=1, max_length=20000)
    chart: ChartSpec | None = None


class SavedReport(BaseModel):
    id: str
    owner: str
    name: str
    question: str
    sql: str
    chart: ChartSpec | None = None
    created_at: str
    last_run_at: str | None = None
    last_status: str | None = None
    schedule: dict | None = None
    next_run_at: str | None = None


class DenialModelInfo(BaseModel):
    version: str
    model_name: str | None = None
    threshold: float
    source: str


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    engine: str
    data_version: str | None = None
    data_as_of: str | None = None
    denial_model: DenialModelInfo | None = None


class SwitchableUser(BaseModel):
    user_id: str
    role: str
    clients: int


class WhoAmI(BaseModel):
    user_id: str
    role: str
    client_ids: list[str]
    can_predict: bool
    clients_total: int | None = None    # clients in the warehouse
    clients_visible: int | None = None  # all of them for internal users, else the user's scope
    switchable_users: list[SwitchableUser] = Field(default_factory=list)  # local runs only (X-Dev-User)
