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


class DenialModelInfo(BaseModel):
    version: str
    model_name: str | None = None
    threshold: float
    source: str


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    engine: str
    data_version: str | None = None
    denial_model: DenialModelInfo | None = None
