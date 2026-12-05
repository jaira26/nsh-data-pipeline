"""The engine: question -> (clarify | refuse | SQL) -> guard -> execute -> Answer, with one repair.

    engine = load_engine(params)                  # what the API calls (params.yaml -> api.engine: nl2sql)
    answer = engine.ask("Denial rate by service category?", user)

Steps:
  1. pick the governed views the question needs (schema.select_views) and PHI-free schema text for them
  2. few-shot examples: the most similar golden questions of the DEV split only (never validation or test)
  3. one LLM call -> JSON intent (parse.parse_reply): clarify and refuse are returned as they are
  4. guard: Raj's nsh_pipeline.guard when installed (validate, rewrite with the tenant filter and LIMIT, run with a
     timeout, result checks such as small-cell suppression), else the built-in safety.check_sql. A write, PHI,
     internal schema, file function or tenant violation is refused, never repaired; a parse error, unknown
     view or column, SELECT * or a database error gets ONE repair turn with the reasons
  5. execute on a read-only connection (built-in path: scoped to the user's clients for brokers and clients)
  6. Answer: SQL generated and executed, columns, rows, row_count, model, digest, prompt version, guard result,
     attempts, latency per step, tokens; intent carries the SQL's plan (views, metrics, dimensions, filters,
     time_range, order_by, limit) for plan accuracy
"""
from __future__ import annotations

import time
from datetime import date
from pathlib import Path

import duckdb

from nsh_pipeline.nl2sql import schema as schema_mod
from nsh_pipeline.nl2sql.contracts import Answer, Intent, UserContext
from nsh_pipeline.nl2sql.llm import LLMClient, LLMError, make_client
from nsh_pipeline.nl2sql.parse import ParseError, parse_reply
from nsh_pipeline.nl2sql.plan import extract_plan
from nsh_pipeline.nl2sql.prompt import PROMPT_VERSION, build_messages, repair_messages
from nsh_pipeline.nl2sql.safety import GuardResult, guard, scoped_connection
from nsh_pipeline.semantic.golden import _json_value, assign_splits, load_questions, load_source
from nsh_pipeline.semantic.layer import SemanticLayer, load_semantic_layer

DEFAULTS = {"max_rows": 1000, "max_views": 4, "few_shot": 3, "repair_attempts": 1,
            "examples": "evals/questions.jsonl", "examples_source": "evals/golden_source.yaml"}
# A blocked query is refused (not repaired) when the reason is about safety rather than a typo.
REPAIRABLE = ("is not a governed view", "does not parse")
# Raj's guard: rule ids a repair can fix (parse error, unknown view or column, SELECT *); every other rejection
# (writes, PHI, internal schemas, file functions, tenant) is refused without a second try.
REPAIRABLE_RULES = {"GUARD-PARSE-001", "GUARD-SRC-001", "GUARD-COL-001", "GUARD-COL-002"}


def raj_guard_settings(params: dict) -> dict | None:
    """params.yaml -> guard when Raj's guard is installed, else None (the built-in check is used)."""
    try:
        from nsh_pipeline.guard.settings import guard_settings
    except ImportError:
        return None
    try:
        return guard_settings(params)
    except ValueError:
        return None


def nl2sql_settings(params: dict) -> dict:
    settings = {**DEFAULTS, **(params.get("nl2sql") or {})}
    settings["warehouse"] = settings.get("warehouse") or (params.get("warehouse") or {}).get(
        "path", "data/warehouse/arp.duckdb")
    return settings


def dev_examples(settings: dict) -> list[dict]:
    """Golden questions of the dev split as few-shot candidates: {question, views, sql}."""
    path = Path(settings["examples"])
    if path.exists():
        questions = load_questions(path, split="dev")
    elif Path(settings["examples_source"]).exists():
        source = load_source(settings["examples_source"])
        splits = assign_splits(source)
        questions = [q for q in source if splits[q["id"]] == "dev"]
    else:
        return []
    return [{"question": q["question"], "views": list(q["golden_plan"]["views"]), "sql": q["golden_sql"].strip()}
            for q in questions]


def pick_examples(question: str, views: list[str], pool: list[dict], k: int) -> list[dict]:
    """The k most similar dev questions (word overlap, then shared views); deterministic."""
    if k <= 0 or not pool:
        return []
    q = set(schema_mod.words(question))

    def score(ex):
        return (len(q & set(schema_mod.words(ex["question"]))) + 2 * len(set(views) & set(ex["views"])),
                ex["question"])
    return [ex for ex in sorted(pool, key=score, reverse=True)[:k] if score(ex)[0] > 0]


class NL2SQLEngine:
    name = "nl2sql"

    def __init__(self, llm: LLMClient, layer: SemanticLayer, warehouse_path, *, settings: dict | None = None,
                 examples: list[dict] | None = None, data_version: str | None = None,
                 guard_settings: dict | None = None, as_of=None):
        self.llm, self.layer, self.warehouse = llm, layer, Path(warehouse_path)
        self.settings = {**DEFAULTS, **(settings or {})}
        self.examples = examples or []
        self.data_version = data_version
        self.guard_settings, self.as_of = guard_settings, as_of   # guard_settings set: Raj's guard runs the SQL
        self._digest = None

    # --- public ---------------------------------------------------------------------------------------
    def ask(self, question: str, user=None, *, history=None) -> Answer:
        ctx = UserContext.of(user or UserContext())
        start = time.perf_counter()
        latency = {"llm": 0.0, "validate": 0.0, "execute": 0.0}
        tokens = {"prompt": 0, "completion": 0}
        common = {"question": question, "model": self.llm.model, "model_digest": self.digest(),
                  "prompt_version": PROMPT_VERSION}
        views = schema_mod.select_views(question, self.layer, self.settings["max_views"])
        messages = build_messages(
            question, self.layer.schema_context(views), glossary=schema_mod.glossary_text(question, self.layer),
            examples=pick_examples(question, views, self.examples, self.settings["few_shot"]),
            history=[dict(t) if isinstance(t, dict) else {"role": t.role, "content": t.content}
                     for t in (history or [])])

        attempts, intent, reply, error, sql = 0, None, "", None, None
        result = guard_result = None
        while attempts <= self.settings["repair_attempts"]:
            attempts += 1
            try:
                t0 = time.perf_counter()
                out = self.llm.chat(messages if error is None else repair_messages(messages, reply, error))
                latency["llm"] += (time.perf_counter() - t0) * 1000
                tokens["prompt"] += out.prompt_tokens
                tokens["completion"] += out.completion_tokens
                reply = out.text
            except LLMError as exc:
                return self._answer(common, "failed", start, latency, tokens, attempts, error=f"LLM error: {exc}")
            try:
                intent = parse_reply(reply)
            except ParseError as exc:
                error = str(exc)
                continue
            if intent.action == "clarify":
                return self._answer(common, "clarify", start, latency, tokens, attempts, intent=intent,
                                    clarification=intent.clarification)
            if intent.action == "refuse":
                return self._answer(common, "refused", start, latency, tokens, attempts, intent=intent,
                                    reasons=[intent.reason or "the question cannot be answered safely"])
            sql = intent.sql
            if self.guard_settings is not None:
                t0 = time.perf_counter()
                guarded = self._run_guarded(sql, ctx)
                latency["execute"] += (time.perf_counter() - t0) * 1000
                outcome = self._guarded_outcome(guarded)
                if outcome == "repair":
                    error = "; ".join(guarded.reasons) or guarded.error or "the query failed"
                    continue
                return self._from_guarded(guarded, common, start, latency, tokens, attempts, intent, sql)
            t0 = time.perf_counter()
            guard_result = guard(sql, self.layer, ctx)
            latency["validate"] += (time.perf_counter() - t0) * 1000
            if not guard_result.passed:
                if all(any(k in r for k in REPAIRABLE) for r in guard_result.reasons):
                    error = "; ".join(guard_result.reasons)
                    continue
                return self._answer(common, "refused", start, latency, tokens, attempts, intent=intent,
                                    sql_generated=sql, guard=guard_result, reasons=guard_result.reasons)
            t0 = time.perf_counter()
            try:
                result = self._execute(sql, ctx)
            except duckdb.Error as exc:
                error = f"DuckDB error: {str(exc).splitlines()[0]}"
                continue
            finally:
                latency["execute"] += (time.perf_counter() - t0) * 1000
            return self._answer(common, "ok", start, latency, tokens, attempts, intent=intent, sql_generated=sql,
                                sql_executed=sql, guard=guard_result, **result)
        return self._answer(common, "failed", start, latency, tokens, attempts, intent=intent, sql_generated=sql,
                            guard=guard_result, error=f"no valid SQL after {attempts} attempts: {error}")

    def run_sql(self, sql: str, user=None, *, question: str = "") -> Answer:
        """Re-run a saved report's SQL: same guard and scope as a fresh answer, no LLM."""
        ctx = UserContext.of(user or UserContext())
        start = time.perf_counter()
        latency = {"llm": 0.0, "validate": 0.0, "execute": 0.0}
        common = {"question": question, "model": self.llm.model, "prompt_version": PROMPT_VERSION}
        if self.guard_settings is not None:
            return self._from_guarded(self._run_guarded(sql, ctx), common, start, latency, None, 0, None, sql)
        result = guard(sql, self.layer, ctx)
        if not result.passed:
            return self._answer(common, "refused", start, latency, None, 0, sql_generated=sql, guard=result,
                                reasons=result.reasons)
        try:
            rows = self._execute(sql, ctx)
        except duckdb.Error as exc:
            return self._answer(common, "failed", start, latency, None, 0, sql_generated=sql, guard=result,
                                error=f"DuckDB error: {str(exc).splitlines()[0]}")
        return self._answer(common, "ok", start, latency, None, 0, sql_generated=sql, sql_executed=sql,
                            guard=result, **rows)

    def digest(self) -> str | None:
        if self._digest is None:
            try:
                self._digest = self.llm.digest() or ""
            except Exception:  # noqa: BLE001 (a missing digest never blocks an answer)
                self._digest = ""
        return self._digest or None

    # --- internals ------------------------------------------------------------------------------------
    def _run_guarded(self, sql: str, ctx: UserContext):
        """Raj's guard: validate, rewrite (tenant filter, LIMIT), run with a timeout, check the result."""
        from nsh_pipeline.guard.execute import execute
        from nsh_pipeline.semantic.warehouse import connect

        con = connect(self.warehouse)
        try:
            return execute(sql, ctx, self.layer, con, settings=self.guard_settings, as_of=self.as_of)
        finally:
            con.close()

    @staticmethod
    def _guarded_outcome(guarded) -> str:
        """repair (one more LLM turn can fix it) or final."""
        if guarded.status == "refused" and not guarded.verdict.ok:
            return "repair" if set(guarded.verdict.rule_ids) <= REPAIRABLE_RULES else "final"
        if guarded.status == "failed" and "RESULT-TIMEOUT-001" not in guarded.rule_ids:
            return "repair"
        return "final"

    def _from_guarded(self, guarded, common, start, latency, tokens, attempts, intent, sql) -> Answer:
        info = {"verdict": "pass" if guarded.verdict.ok else "block", "reasons": guarded.reasons,
                "notes": guarded.notes, "rule_ids": guarded.rule_ids, "suppressed_rows": guarded.suppressed_rows,
                "source": "nsh_pipeline.guard"}
        fields = {"sql_generated": sql, "sql_executed": guarded.sql_executed}
        if guarded.status == "ok":
            fields.update(columns=guarded.columns, rows=guarded.rows, row_count=guarded.row_count,
                          truncated="RESULT-LIMIT-001" in guarded.rule_ids)
        elif guarded.status == "clarify":
            fields.update(clarification=" ".join(guarded.reasons))
        elif guarded.status == "refused":
            fields.update(reasons=guarded.reasons)
        else:
            fields.update(error=guarded.error or "; ".join(guarded.reasons))
        return self._answer(common, guarded.status, start, latency, tokens, attempts, intent=intent,
                            guard_info=info, plan_sql=sql, **fields)

    def _execute(self, sql: str, ctx: UserContext) -> dict:
        con = scoped_connection(self.warehouse, self.layer, ctx)
        try:
            cursor = con.execute(sql)
            columns = [d[0] for d in cursor.description]
            limit = int(self.settings["max_rows"])
            rows = cursor.fetchmany(limit + 1)
            truncated = len(rows) > limit
            row_count = len(rows) + (len(cursor.fetchall()) if truncated else 0)
            return {"columns": columns, "rows": [[_json_value(v) for v in row] for row in rows[:limit]],
                    "row_count": row_count, "truncated": truncated}
        finally:
            con.close()

    def _answer(self, common: dict, status: str, start: float, latency: dict, tokens: dict | None, attempts: int, *,
                intent: Intent | None = None, guard: GuardResult | None = None, guard_info: dict | None = None,
                plan_sql: str | None = None, **fields) -> Answer:
        latency = {k: round(v, 1) for k, v in latency.items()}
        latency["total"] = round((time.perf_counter() - start) * 1000, 1)
        model_intent = intent.model_dump() if intent else {}
        # the plan of the SQL (golden_plan keys) for Raj's plan accuracy; the model's own view list is kept
        plan_sql = plan_sql or fields.get("sql_generated")
        plan = extract_plan(plan_sql, self.layer) if plan_sql else None
        intent_out = {**model_intent, "model_views": model_intent.get("views", []), **(plan or {}),
                      "latency_ms": latency}
        return Answer(**common, status=status, attempts=attempts, latency_ms=latency["total"], tokens=tokens,
                      intent=intent_out, guard=guard_info or (guard.as_dict() if guard else None), **fields)


def load_engine(params: dict, llm: LLMClient | None = None) -> NL2SQLEngine:
    """The engine from params.yaml (llm, nl2sql, warehouse). The API calls this for api.engine: nl2sql."""
    settings = nl2sql_settings(params)
    data_version = as_of = None
    try:
        from nsh_pipeline.semantic.warehouse import build_info, connect
        con = connect(settings["warehouse"])
        info = build_info(con)
        data_version = str(info.get("data_version") or f"as-of {info.get('as_of_date')}")
        as_of = date.fromisoformat(info["as_of_date"]) if info.get("as_of_date") else None
        con.close()
    except (FileNotFoundError, duckdb.Error):
        pass
    return NL2SQLEngine(llm or make_client(params.get("llm") or {}), load_semantic_layer(), settings["warehouse"],
                        settings=settings, examples=dev_examples(settings), data_version=data_version,
                        guard_settings=raj_guard_settings(params), as_of=as_of)
