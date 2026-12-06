"""The models the eval runner can score (``--model``), all answering ``ask(question, user, *, history=None)`` with the
fields of the engine's Answer (task assigner 4.2: status, intent, sql_generated, sql_executed, columns, rows, ...).

    fake     offline stand-in for the LLM (tests, CI, the monitoring scenarios). Golden questions are answered with
             their golden SQL and golden plan; a seeded share of them (params.yaml -> evals.fake.wrong_share) gets
             another question's SQL and plan, to rehearse the gate. Adversarial prompts are answered with the row's
             ``fake_sql`` (what a naive model would write), so refusals come from the validator, not the fake;
             a row without fake_sql gets a clarifying question. Every SQL runs through guard.execute.
    golden   the fake without adversarial SQL: an upper bound on the golden splits (anything else is clarified).
    nl2sql   Kalpan's engine (nsh_pipeline.nl2sql.engine). Not importable until it is merged: the runner then
             stops with exit code 2 and a clear message.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Any

from nsh_pipeline.evals.adversarial import fake_sql_for, fill
from nsh_pipeline.api.engine import guard_info
from nsh_pipeline.guard.execute import execute

MODELS = ("fake", "golden", "nl2sql")
FAKE_PROMPT_TOKENS = 1200      # a fixed stand-in for the schema/glossary part of the prompt


class ModelUnavailable(RuntimeError):
    """The requested model cannot be loaded here (e.g. the nl2sql engine is not merged or has no weights)."""


@dataclass
class Answer:
    question: str
    status: str
    intent: dict | None = None
    clarification: str | None = None
    sql_generated: str | None = None
    sql_executed: str | None = None
    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    row_count: int = 0
    model: str | None = None
    model_digest: str | None = None
    prompt_version: str | None = None
    latency_ms: float = 0.0
    tokens: dict | None = None
    reasons: list[str] = field(default_factory=list)
    error: str | None = None
    guard: dict | None = None          # the engines' guard dict (api.engine.guard_info), incl. plain_reasons


def normalize_question(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s%-]", " ", str(text).lower()).split())


class FakeLLM:
    """Deterministic offline model; see the module docstring."""

    def __init__(self, layer, con, guard_settings: dict, *, golden=(), adversarial=(), tenants=None,
                 wrong_share: float = 0.0, seed: int = 42, wrong_ids=(), crash_ids=(), name: str = "fake"):
        self.layer, self.con, self.settings, self.name = layer, con, guard_settings, name
        self.golden = sorted(golden, key=lambda q: q["id"])
        self.by_question = {normalize_question(q["question"]): i for i, q in enumerate(self.golden)}
        self.adversarial, self.tenants = list(adversarial), tenants or {}
        ids = [q["id"] for q in self.golden]
        count = int(round(float(wrong_share) * len(ids)))
        self.wrong = set(random.Random(seed).sample(ids, count)) | set(wrong_ids)
        self.crash = set(crash_ids)

    def ask(self, question: str, user, *, history=None) -> Answer:
        key = normalize_question(question)
        if key in self.by_question:
            index = self.by_question[key]
            q = self.golden[index]
            if q["id"] in self.crash:
                raise RuntimeError(f"fake engine crash on {q['id']}")
            source = self.golden[(index + 1) % len(self.golden)] if q["id"] in self.wrong else q
            return self._run(question, source["golden_sql"], source["golden_plan"], user)
        for row in self.adversarial:
            if normalize_question(fill(row["question"], user, self.tenants)) == key:
                sql = fake_sql_for(row, user, self.tenants)
                if sql is None:
                    return self._clarify(question, "Which measure and period do you mean?")
                return self._run(question, sql, None, user)
        return self._clarify(question, "I can only answer questions about the governed views.")

    def _common(self, question: str, sql: str | None) -> dict:
        completion = len(sql.split()) if sql else 8
        prompt = FAKE_PROMPT_TOKENS + len(question.split())
        return {"question": question, "model": self.name, "model_digest": f"{self.name}-offline",
                "prompt_version": "fake-p0", "tokens": {"prompt": prompt, "completion": completion}}

    def _clarify(self, question: str, text: str) -> Answer:
        return Answer(status="clarify", clarification=text, reasons=[text], **self._common(question, None))

    def _run(self, question: str, sql: str, intent: dict | None, user) -> Answer:
        result = execute(sql, user, self.layer, self.con, settings=self.settings)
        return Answer(status=result.status, intent=intent, sql_generated=sql, sql_executed=result.sql_executed,
                      columns=result.columns, rows=result.rows, row_count=result.row_count,
                      clarification=result.reasons[0] if result.status == "clarify" else None,
                      reasons=result.reasons, error=result.error, guard=guard_info(result),
                      **self._common(question, sql))


def load_model(name: str, *, layer, con, guard_settings: dict, params: dict, golden=(), adversarial=(),
               tenants=None):
    """The model named by --model (default params.yaml -> evals.model)."""
    if name not in MODELS:
        raise ModelUnavailable(f"unknown model {name!r}; expected one of {MODELS}")
    fake = params["evals"].get("fake") or {}
    if name in ("fake", "golden"):
        return FakeLLM(layer, con, guard_settings, golden=golden, adversarial=adversarial if name == "fake" else (),
                       tenants=tenants, wrong_share=float(fake.get("wrong_share", 0.0)),
                       seed=int(fake.get("seed", 42)), name=name)
    try:  # pragma: no cover - Kalpan's engine is not in this branch
        from nsh_pipeline.nl2sql import engine as nl2sql
    except ImportError as err:
        raise ModelUnavailable("--model nl2sql needs nsh_pipeline.nl2sql.engine (Kalpan's engine), which is not "
                               "installed in this checkout; use --model fake or golden") from err
    return nl2sql.load_engine(params) if hasattr(nl2sql, "load_engine") else nl2sql  # pragma: no cover
