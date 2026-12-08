"""The question-answering engine behind /ask: Kalpan's text-to-SQL engine, or a stand-in.

The API only needs `engine.ask(question, user, history=...)` returning an object with the fields of
Kalpan's `Answer` (task assigner section 4.2): request_id, question, status (ok | clarify | refused |
failed), clarification, intent, sql_generated, sql_executed, columns, rows, row_count, truncated, model,
model_digest, prompt_version, guard, attempts, latency_ms, reasons, error, steps, definitions. Fields are read by
name, so `nsh_pipeline.nl2sql.engine` plugs in unchanged (`api.engine: nl2sql`).

Stand-ins (`api.engine`):
    fake    canned answers, no database: the API tests (offline, like every test in this repo)
    golden  answers the golden questions (evals/) word for word with their golden SQL. The SQL runs through
            Raj's guard (nsh_pipeline.guard.execute: validation, tenant filter, row cap, result checks), so
            brokers and clients get their own clients' numbers. For running the app without an LLM
            (laptops, the usability test); NOT the product. Without the guard it answers internal users only.
"""
from __future__ import annotations

import re
import threading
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
    truncated: bool = False
    model: str | None = None
    model_digest: str | None = None
    prompt_version: str | None = None
    guard: dict | None = None
    attempts: int = 0
    latency_ms: float = 0.0
    tokens: dict | None = None
    reasons: list[str] = field(default_factory=list)
    error: str | None = None
    steps: list[dict] = field(default_factory=list)      # what the engine did, in order (understand ... execute)
    definitions: dict = field(default_factory=dict)      # semantic-layer metrics, views and terms it used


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
    out["truncated"] = bool(out["truncated"])
    out["guard"] = dict(out["guard"]) if isinstance(out["guard"], dict) else None
    out["intent"] = dict(out["intent"]) if isinstance(out["intent"], dict) else None
    out["steps"] = [dict(step) for step in (out["steps"] or []) if isinstance(step, dict)]
    out["definitions"] = dict(out["definitions"]) if isinstance(out["definitions"], dict) else {}
    return out


def guard_info(guarded) -> dict:
    """Raj's GuardedResult -> the `guard` dict of Kalpan's Answer (same keys, so the API reads both alike)."""
    return {"verdict": "pass" if guarded.verdict.ok else "block", "reasons": guarded.reasons,
            "notes": guarded.notes, "rule_ids": guarded.rule_ids, "suppressed_rows": guarded.suppressed_rows,
            "source": "nsh_pipeline.guard"}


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
    MODEL = "golden-sql (no LLM)"

    def __init__(self, questions: list[dict], connection, data_version: str | None = None, max_rows: int = 1000,
                 *, layer=None, guard_settings: dict | None = None, as_of=None):
        self.by_question = {normalize_question(q["question"]): q for q in questions}
        self.golden_sql = {" ".join(q["golden_sql"].split()) for q in questions}
        self.examples = [q["question"] for q in questions[:5]]
        self.con, self.data_version, self.max_rows = connection, data_version, max_rows
        self.layer, self.guard_settings, self.as_of = layer, guard_settings, as_of
        self._lock = threading.Lock()  # one DuckDB connection, used by one request at a time

    @property
    def guarded(self) -> bool:
        return self.guard_settings is not None and self.layer is not None

    @classmethod
    def from_files(cls, questions_path, warehouse_path, data_version: str | None = None, max_rows: int = 1000,
                   *, layer=None, guard_settings: dict | None = None, as_of=None):
        from nsh_pipeline.semantic.warehouse import connect

        path = Path(questions_path)
        if path.suffix == ".jsonl":
            from nsh_pipeline.semantic.golden import load_questions
            questions = load_questions(path)
        else:
            questions = yaml.safe_load(path.read_text(encoding="utf-8"))["questions"]
        return cls(questions, connect(warehouse_path), data_version=data_version, max_rows=max_rows, layer=layer,
                   guard_settings=guard_settings, as_of=as_of)

    def _common(self, question: str) -> dict:
        return {"question": question, "model": self.MODEL, "prompt_version": None}

    def ask(self, question: str, user, *, history=None) -> EngineAnswer:
        start, common = time.perf_counter(), self._common(question)
        if not self.guarded and getattr(user, "role", None) != "internal":
            return EngineAnswer(status="refused", reasons=["the golden stand-in has no tenant filter without the "
                                                           "SQL guard: internal users only"], **common)
        golden = self.by_question.get(normalize_question(question))
        if golden is None:
            examples = "; ".join(self.examples)
            return EngineAnswer(status="clarify", clarification="Until the LLM is connected I can answer the "
                                f"evaluation questions word for word, for example: {examples}", **common)
        return self._execute(golden["golden_sql"].strip(), user, start, common)

    def _execute(self, sql: str, user, start: float, common: dict) -> EngineAnswer:
        def done(**fields) -> EngineAnswer:
            return EngineAnswer(sql_generated=sql, attempts=1,
                                latency_ms=round((time.perf_counter() - start) * 1000, 1), **common, **fields)

        if self.guarded:
            from nsh_pipeline.guard.execute import execute

            t0 = time.perf_counter()
            with self._lock:
                guarded = execute(sql, user, self.layer, self.con, settings=self.guard_settings, as_of=self.as_of)
            executed_ms = round((time.perf_counter() - t0) * 1000, 1)
            fields = {"status": guarded.status, "sql_executed": guarded.sql_executed, "guard": guard_info(guarded),
                      "intent": {"latency_ms": {"llm": 0.0, "validate": 0.0, "execute": executed_ms}}}
            if guarded.status == "ok":
                fields.update(columns=guarded.columns, rows=guarded.rows[: self.max_rows],
                              row_count=guarded.row_count, truncated="RESULT-LIMIT-001" in guarded.rule_ids)
            elif guarded.status == "clarify":
                fields.update(clarification=" ".join(guarded.reasons))
            elif guarded.status == "refused":
                fields.update(reasons=guarded.reasons)
            else:
                fields.update(error=guarded.error or "; ".join(guarded.reasons))
            return done(**fields)
        from nsh_pipeline.semantic.golden import run_query

        with self._lock:
            result = run_query(self.con, sql)  # as written: an outer LIMIT could drop the query's ORDER BY
        rows = result["rows"]
        return done(status="ok", sql_executed=sql, columns=result["columns"], rows=rows[: self.max_rows],
                    row_count=len(rows))

    def run_sql(self, sql: str, user, *, question: str = "") -> EngineAnswer:
        """Re-run a saved report. With the guard any SQL is validated like a fresh answer; without it only
        golden SQL may run, for internal users."""
        start, common = time.perf_counter(), self._common(question)
        if not self.guarded:
            if getattr(user, "role", None) != "internal":
                return EngineAnswer(status="refused", reasons=["the golden stand-in re-runs reports for internal "
                                                               "users only without the SQL guard"], **common)
            if " ".join(sql.split()) not in self.golden_sql:
                return EngineAnswer(status="refused", reasons=["only golden SQL can be re-run without the SQL "
                                                               "guard"], **common)
        return self._execute(sql.strip(), user, start, common)


def golden_guard(params: dict):
    """(semantic layer, guard settings, as-of date) for the golden stand-in, or Nones without the guard."""
    try:
        from datetime import date

        from nsh_pipeline.guard.settings import guard_settings
        from nsh_pipeline.semantic.layer import load_semantic_layer

        from nsh_pipeline.api.catalog import warehouse_info
        as_of = warehouse_info(params).get("as_of_date")
        return load_semantic_layer(), guard_settings(params), date.fromisoformat(as_of) if as_of else None
    except Exception:  # noqa: BLE001 - no guard section or no semantic layer: the stand-in runs unguarded
        return None, None, None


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
        layer, guard, as_of = golden_guard(params)
        return GoldenEngine.from_files(questions, warehouse, data_version=settings.get("data_version"),
                                       max_rows=settings["max_rows"], layer=layer, guard_settings=guard,
                                       as_of=as_of)
    # Kalpan's engine (section 4.2): reads params.yaml -> llm, nl2sql, guard; runs SQL through Raj's guard.
    from nsh_pipeline.nl2sql import engine as nl2sql  # pragma: no cover
    return nl2sql.load_engine(params)  # pragma: no cover
