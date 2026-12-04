"""The question-answering engine behind /ask, and stand-ins until Kalpan's engine is merged.

The API only needs `engine.ask(question, user, history=...)` returning an object with the fields of
Kalpan's `Answer` (task assigner section 4.2): request_id, question, status (ok | clarify | refused |
failed), clarification, sql_executed, columns, rows, row_count, model, model_digest, prompt_version,
latency_ms, reasons, error. Fields are read by name, so the real `nsh_pipeline.nl2sql.engine` plugs in
unchanged (`api.engine: nl2sql`).

Stand-ins (`api.engine`):
    fake    canned answers, no database: the API tests (offline, like every test in this repo)
    golden  answers the golden questions (evals/) by running their golden SQL on the read-only warehouse.
            For building and demoing the app before the LLM exists; NOT the product. It has no SQL
            validator, so it answers internal users only and refuses brokers and clients (no tenant filter).
"""
from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import yaml

ENGINES = ("fake", "golden", "nl2sql")


@dataclass
class EngineAnswer:
    """The engine's answer, with the field names of Kalpan's `Answer` (section 4.2)."""
    question: str
    status: str
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    clarification: str | None = None
    intent: dict | None = None
    sql_generated: str | None = None
    sql_executed: str | None = None
    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    row_count: int = 0
    model: str | None = None
    model_digest: str | None = None
    prompt_version: str | None = None
    attempts: int = 0
    latency_ms: float = 0.0
    tokens: dict | None = None
    reasons: list[str] = field(default_factory=list)
    error: str | None = None


class Engine(Protocol):
    name: str
    data_version: str | None

    def ask(self, question: str, user, *, history=None) -> Any: ...


def answer_fields(answer) -> dict:
    """Read an engine answer (EngineAnswer or Kalpan's Answer) into a plain dict, by field name."""
    names = EngineAnswer.__dataclass_fields__
    out = {name: getattr(answer, name, None) for name in names}
    out["columns"] = list(out["columns"] or [])
    out["rows"] = [list(row) for row in (out["rows"] or [])]
    out["row_count"] = int(out["row_count"] if out["row_count"] is not None else len(out["rows"]))
    out["reasons"] = list(out["reasons"] or [])
    return out


def normalize_question(text: str) -> str:
    """Lower-case, single spaces, no punctuation: the key for golden lookup and the answer cache."""
    return " ".join(re.sub(r"[^\w\s%-]", " ", text.lower()).split())


class FakeEngine:
    """Deterministic canned answers for tests (keyword-driven, no database)."""
    name = "fake"
    data_version = "fake-data"

    def __init__(self, columns=("service_category", "denial_rate"),
                 rows=(("Dental", 0.142), ("Medical", 0.081), ("Vision", 0.120))):
        self.columns, self.rows, self.calls = list(columns), [list(r) for r in rows], 0

    def ask(self, question: str, user, *, history=None) -> EngineAnswer:
        self.calls += 1
        text = question.lower()
        common = {"question": question, "model": "fake-llm", "model_digest": "sha256:fake", "prompt_version": "p0",
                  "latency_ms": 1.0}
        if "boom" in text:
            raise RuntimeError("engine crashed")
        if "drop table" in text or "ssn" in text:
            return EngineAnswer(status="refused", reasons=["not a read-only question about governed views"],
                                **common)
        if "which" in text and "best" in text:
            return EngineAnswer(status="clarify", clarification="Best by which metric: denial rate or volume?",
                                **common)
        if "fail" in text:
            return EngineAnswer(status="failed", error="SQL did not run after one repair", **common)
        sql = "SELECT service_category, denial_rate FROM swipes_view"
        return EngineAnswer(status="ok", sql_generated=sql, sql_executed=sql, columns=list(self.columns),
                            rows=[list(r) for r in self.rows], row_count=len(self.rows), **common)

    def run_sql(self, sql: str, user, *, question: str = "") -> EngineAnswer:
        """Re-run a saved report's SQL (canned result; "DROP" is refused like a validator would)."""
        self.calls += 1
        if "drop" in sql.lower():
            return EngineAnswer(question=question, status="refused", reasons=["not a read-only SELECT"])
        return EngineAnswer(question=question, status="ok", sql_executed=sql, columns=list(self.columns),
                            rows=[list(r) for r in self.rows], row_count=len(self.rows), model="fake-llm",
                            prompt_version="p0")


class GoldenEngine:
    """Answers golden questions with their golden SQL on the read-only warehouse (development stand-in)."""
    name = "golden"

    def __init__(self, questions: list[dict], connection, data_version: str | None = None, max_rows: int = 1000):
        self.by_question = {normalize_question(q["question"]): q for q in questions}
        self.golden_sql = {" ".join(q["golden_sql"].split()) for q in questions}
        self.examples = [q["question"] for q in questions[:5]]
        self.con, self.data_version, self.max_rows = connection, data_version, max_rows

    @classmethod
    def from_files(cls, questions_path, warehouse_path, data_version: str | None = None, max_rows: int = 1000):
        from nsh_pipeline.semantic.warehouse import connect

        path = Path(questions_path)
        if path.suffix == ".jsonl":
            from nsh_pipeline.semantic.golden import load_questions
            questions = load_questions(path)
        else:
            questions = yaml.safe_load(path.read_text(encoding="utf-8"))["questions"]
        return cls(questions, connect(warehouse_path), data_version=data_version, max_rows=max_rows)

    def ask(self, question: str, user, *, history=None) -> EngineAnswer:
        start = time.perf_counter()
        common = {"question": question, "model": "golden-sql (no LLM)", "prompt_version": None}
        if getattr(user, "role", None) != "internal":
            return EngineAnswer(status="refused", reasons=["the golden stand-in has no tenant filter: internal "
                                                           "users only until the SQL validator is connected"],
                                **common)
        golden = self.by_question.get(normalize_question(question))
        if golden is None:
            examples = "; ".join(self.examples)
            return EngineAnswer(status="clarify", clarification="Until the LLM is connected I can answer the "
                                f"evaluation questions word for word, for example: {examples}", **common)
        return self._execute(golden["golden_sql"].strip(), start, common)

    def _execute(self, sql: str, start: float, common: dict) -> EngineAnswer:
        from nsh_pipeline.semantic.golden import run_query

        result = run_query(self.con, sql)  # as written: an outer LIMIT could drop the query's ORDER BY
        rows = result["rows"]
        return EngineAnswer(status="ok", sql_generated=sql, sql_executed=sql, columns=result["columns"],
                            rows=rows[: self.max_rows], row_count=len(rows), attempts=1,
                            latency_ms=round((time.perf_counter() - start) * 1000, 1), **common)

    def run_sql(self, sql: str, user, *, question: str = "") -> EngineAnswer:
        """Re-run a saved report. Without the SQL validator, only golden SQL may run, for internal users."""
        start = time.perf_counter()
        common = {"question": question, "model": "golden-sql (no LLM)", "prompt_version": None}
        if getattr(user, "role", None) != "internal":
            return EngineAnswer(status="refused", reasons=["the golden stand-in re-runs reports for internal users "
                                                           "only until the SQL validator is connected"], **common)
        if " ".join(sql.split()) not in self.golden_sql:
            return EngineAnswer(status="refused", reasons=["only golden SQL can be re-run until the SQL validator "
                                                           "is connected"], **common)
        return self._execute(sql.strip(), start, common)


def load_engine(settings: dict, params: dict):
    """The engine named by params.yaml -> api.engine."""
    kind = settings["engine"]
    if kind not in ENGINES:
        raise ValueError(f"Unknown api.engine {kind!r}; expected one of {ENGINES}")
    if kind == "fake":
        return FakeEngine()
    if kind == "golden":
        golden = params.get("golden") or {}
        questions = Path(golden.get("out", "evals/questions.jsonl"))
        if not questions.exists():
            questions = Path(golden.get("source", "evals/golden_source.yaml"))
        warehouse = (params.get("warehouse") or {}).get("path", "data/warehouse/arp.duckdb")
        return GoldenEngine.from_files(questions, warehouse, data_version=settings.get("data_version"),
                                       max_rows=settings["max_rows"])
    # Kalpan's engine (section 4.2: module-level ask(question, user, *, history=None) -> Answer). Not merged
    # yet; adapt here once it is (e.g. map User to his UserContext).
    from nsh_pipeline.nl2sql import engine as nl2sql  # pragma: no cover
    return nl2sql.load_engine(params) if hasattr(nl2sql, "load_engine") else nl2sql  # pragma: no cover
