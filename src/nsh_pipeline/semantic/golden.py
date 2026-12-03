"""Golden stage: evals/golden_source.yaml -> evals/questions.jsonl (with split and expected result).

    python -m nsh_pipeline.semantic.golden --warehouse data/warehouse/arp.duckdb --params params.yaml

Every golden_sql runs read-only on the warehouse; the result becomes ``expected``. Splits are dev / validation /
test (60/20/20), stratified by domain x difficulty and deterministic: questions are ordered by stratum and id,
then dealt from a fixed 10-slot pattern. Output record (interface 4.1):

    {id, question, domain, difficulty, split, golden_plan, golden_sql, expected, tolerance, template_id}
    expected = {"columns": [...], "rows": [[...], ...], "row_count": n}
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import re
from collections import Counter
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import yaml

from nsh_pipeline.config import load_params
from nsh_pipeline.semantic.layer import SemanticLayer, load_semantic_layer
from nsh_pipeline.semantic.warehouse import DEFAULT_PATH, connect

logger = logging.getLogger(__name__)

DOMAINS = ("cards", "eligibility", "claims", "support", "billing", "reserves", "risk")
DIFFICULTIES = ("easy", "medium", "hard")
SPLITS = ("dev", "validation", "test")
# 6 dev, 2 validation, 2 test per 10 consecutive questions of the same stratum.
SPLIT_PATTERN = ("dev", "validation", "dev", "test", "dev", "dev", "validation", "dev", "test", "dev")
REQUIRED = ("id", "question", "domain", "difficulty", "golden_plan", "golden_sql", "tolerance")
FLOAT_DIGITS = 6


def normalize_sql(sql: str) -> str:
    """Case- and whitespace-insensitive form, for duplicate and leakage checks."""
    return re.sub(r"\s+", " ", sql.strip().rstrip(";")).lower()


def _json_value(value):
    if isinstance(value, Decimal):
        value = float(value)
    if isinstance(value, float):
        return None if math.isnan(value) else round(value, FLOAT_DIGITS)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


def run_query(con, sql: str) -> dict:
    """Run one SELECT and return a JSON-ready result: columns, rows, row_count."""
    cursor = con.execute(sql)
    columns = [d[0] for d in cursor.description]
    rows = [[_json_value(v) for v in row] for row in cursor.fetchall()]
    return {"columns": columns, "rows": rows, "row_count": len(rows)}


def load_source(path) -> list[dict]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return raw.get("questions", [])


def check_questions(questions: list[dict], layer: SemanticLayer) -> None:
    """Fail fast on a malformed source file (ids, domains, views in the plan)."""
    ids = Counter(q.get("id") for q in questions)
    duplicates = [i for i, n in ids.items() if n > 1]
    if duplicates:
        raise ValueError(f"duplicate question ids: {duplicates}")
    seen_sql = {}
    for q in questions:
        missing = [k for k in REQUIRED if k not in q]
        if missing:
            raise ValueError(f"{q.get('id')}: missing {missing}")
        if q["domain"] not in DOMAINS:
            raise ValueError(f"{q['id']}: unknown domain {q['domain']!r}")
        if q["difficulty"] not in DIFFICULTIES:
            raise ValueError(f"{q['id']}: unknown difficulty {q['difficulty']!r}")
        for view in q["golden_plan"].get("views", []):
            layer.view(view)  # KeyError for a view outside the semantic layer
        key = normalize_sql(q["golden_sql"])
        if key in seen_sql:
            raise ValueError(f"{q['id']}: same SQL as {seen_sql[key]}")
        seen_sql[key] = q["id"]


def assign_splits(questions: list[dict]) -> dict[str, str]:
    """id -> split, stratified by (domain, difficulty), deterministic."""
    ordered = sorted(questions, key=lambda q: (q["domain"], DIFFICULTIES.index(q["difficulty"]), q["id"]))
    return {q["id"]: SPLIT_PATTERN[i % len(SPLIT_PATTERN)] for i, q in enumerate(ordered)}


def build_golden(source_path, warehouse_path=DEFAULT_PATH, out_path="evals/questions.jsonl",
                 layer: SemanticLayer | None = None) -> list[dict]:
    """Execute every golden SQL and write the question file; return the records."""
    layer = layer or load_semantic_layer()
    questions = load_source(source_path)
    check_questions(questions, layer)
    splits = assign_splits(questions)
    records = []
    con = connect(warehouse_path)
    try:
        for q in sorted(questions, key=lambda q: q["id"]):
            sql = " ".join(q["golden_sql"].split())
            try:
                expected = run_query(con, sql)
            except Exception as exc:  # noqa: BLE001 - report which question broke
                raise ValueError(f"{q['id']}: golden SQL failed: {exc}") from exc
            records.append({
                "id": q["id"], "question": q["question"], "domain": q["domain"],
                "difficulty": q["difficulty"], "split": splits[q["id"]], "golden_plan": q["golden_plan"],
                "golden_sql": sql, "expected": expected, "tolerance": q["tolerance"],
                "template_id": q.get("template_id"),
            })
    finally:
        con.close()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return records


def load_questions(path="evals/questions.jsonl", split: str | None = None) -> list[dict]:
    """Read evals/questions.jsonl (optionally one split) - what the eval runner and the engine use."""
    with open(path, encoding="utf-8") as fh:
        records = [json.loads(line) for line in fh if line.strip()]
    return [r for r in records if split is None or r["split"] == split]


def summary(records: list[dict]) -> dict:
    return {
        "questions": len(records),
        "by_split": dict(Counter(r["split"] for r in records)),
        "by_domain": dict(Counter(r["domain"] for r in records)),
        "by_difficulty": dict(Counter(r["difficulty"] for r in records)),
    }


def main(argv=None) -> list[dict]:
    parser = argparse.ArgumentParser(description="Build evals/questions.jsonl with expected results.")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--warehouse", default=None, help="default: params.yaml warehouse.path")
    parser.add_argument("--source", default=None, help="default: params.yaml golden.source")
    parser.add_argument("--out", default=None, help="default: params.yaml golden.out")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    params = load_params(args.params)
    settings = params.get("golden", {})
    records = build_golden(args.source or settings.get("source", "evals/golden_source.yaml"),
                           args.warehouse or params.get("warehouse", {}).get("path", DEFAULT_PATH),
                           args.out or settings.get("out", "evals/questions.jsonl"))
    print(json.dumps(summary(records), indent=2))
    return records


if __name__ == "__main__":  # pragma: no cover
    main()
