"""Fine-tuning data stage: semantic layer + warehouse -> data/finetune/{train,validation}.jsonl.

    python -m nsh_pipeline.semantic.finetune_data --params params.yaml

Question -> SQL pairs are generated from templates over the semantic layer (metric x dimension x filter x
month), each with several paraphrases. Every SQL is executed on the read-only warehouse and kept only if it
runs and returns rows. Record (interface 4.1):

    {id, question, schema_context_views, sql, template_id}

No leakage: a pair is dropped when its template_id, its SQL, its question text or its (views, result) matches a
TEST question in evals/questions.jsonl. Paraphrases of one template always land in the same split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from nsh_pipeline.config import load_params
from nsh_pipeline.semantic.golden import load_questions, normalize_sql, run_query
from nsh_pipeline.semantic.layer import Column, SemanticLayer, View, load_semantic_layer
from nsh_pipeline.semantic.warehouse import DEFAULT_PATH, connect

logger = logging.getLogger(__name__)

CLIENT_DIMENSIONS = ("state", "group_size_bucket")  # joined from clients_view for views without them

PARAPHRASES = {
    "overall": ["What is the {m}?", "Show me the {m}.", "Tell me the {m} across all clients."],
    "by_dim": ["What is the {m} by {d}?", "Break down the {m} by {d}.", "Show the {m} for each {d}."],
    "by_month": ["Show the {m} by month.", "How did the {m} change month by month?",
                 "Give me the monthly trend of the {m}."],
    "filtered": ["What is the {m} for {d} {x}?", "Show the {m} where {d} is {x}."],
    "in_month": ["What was the {m} in {month}?", "Show the {m} for {month}."],
    "top_n": ["Which {n} {d} groups have the highest {m}?", "Show the top {n} {d} groups by {m}."],
    "by_client_dim": ["What is the {m} by client {d}?", "Break down the {m} by the client's {d}."],
}


@dataclass(frozen=True)
class Template:
    template_id: str
    kind: str
    views: tuple[str, ...]
    sql: str
    slots: dict


def _quote(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _label(col: Column) -> str:
    return col.label or col.name.replace("_", " ")


def _view_months(con, view: View) -> list[pd.Timestamp]:
    if not view.time_column or not view.monthly_questions:
        return []
    sql = (f"SELECT DISTINCT CAST(date_trunc('month', {view.time_column}) AS DATE) AS m FROM {view.name} "
           f"WHERE {view.time_column} IS NOT NULL ORDER BY 1")
    return [pd.Timestamp(r[0]) for r in con.execute(sql).fetchall()]


def view_templates(view: View, layer: SemanticLayer, months: list[pd.Timestamp], top_n=(3, 5)) -> list[Template]:
    """Every template for one view (before execution and leakage filtering)."""
    v = view.name
    dims = [c for c in view.dimensions if c.type != "DATE"]
    enum_dims = [c for c in dims if c.enum and c.type == "VARCHAR"]
    joins_clients = any(j.view == "clients_view" for j in view.joins)
    own_columns = {c.name for c in view.columns}
    out = []

    def add(kind, key, views, sql, **slots):
        out.append(Template(f"{kind}|{v}|{key}", kind, views, sql, slots))

    for m in view.metrics:
        expr = f"{m.sql} AS {m.name}"
        base = {"m": m.label}
        add("overall", m.name, (v,), f"SELECT {expr} FROM {v}", **base)
        for d in dims:
            add("by_dim", f"{m.name}|{d.name}", (v,),
                f"SELECT {d.name}, {expr} FROM {v} GROUP BY {d.name} ORDER BY {d.name}", **base, d=_label(d))
            for n in top_n:
                add("top_n", f"{m.name}|{d.name}|{n}", (v,),
                    f"SELECT {d.name}, {expr} FROM {v} GROUP BY {d.name} "
                    f"ORDER BY {m.name} DESC NULLS LAST, {d.name} LIMIT {n}", **base, d=_label(d), n=n)
        for d in enum_dims:
            for x in d.enum:
                add("filtered", f"{m.name}|{d.name}={x}", (v,),
                    f"SELECT {expr} FROM {v} WHERE {d.name} = {_quote(x)}", **base, d=_label(d), x=x)
        if view.time_column and view.monthly_questions:
            t = view.time_column
            add("by_month", m.name, (v,),
                f"SELECT CAST(date_trunc('month', {t}) AS DATE) AS month, {expr} FROM {v} GROUP BY 1 ORDER BY 1",
                **base)
            for start in months:
                end = start + pd.DateOffset(months=1)
                add("in_month", f"{m.name}|{start:%Y-%m}", (v,),
                    f"SELECT {expr} FROM {v} WHERE {t} >= DATE '{start:%Y-%m-%d}' AND {t} < DATE '{end:%Y-%m-%d}'",
                    **base, month=f"{start:%B %Y}")
        if joins_clients and v != "clients_view":
            clients = layer.view("clients_view")
            for name in CLIENT_DIMENSIONS:
                if name in own_columns:
                    continue
                d = clients.column(name)
                add("by_client_dim", f"{m.name}|{name}", (v, "clients_view"),
                    f"SELECT c.{name}, {expr} FROM {v} JOIN clients_view c ON {v}.client_id = c.client_id "
                    f"GROUP BY c.{name} ORDER BY c.{name}", **base, d=_label(d))
    return out


def all_templates(layer: SemanticLayer, con, top_n=(3, 5)) -> list[Template]:
    templates = []
    for name in layer.views():
        view = layer.view(name)
        templates.extend(view_templates(view, layer, _view_months(con, view), top_n))
    return templates


def _questions(template: Template) -> list[str]:
    return [p.format(**template.slots) for p in PARAPHRASES[template.kind]]


def _result_key(views, result: dict) -> str:
    return json.dumps([sorted(views), result["rows"]], sort_keys=True, default=str)


def leakage_keys(test_questions: list[dict]) -> dict[str, set]:
    """What a fine-tuning pair must not share with any test question."""
    keys = {"template_id": set(), "sql": set(), "question": set(), "result": set()}
    for q in test_questions:
        if q.get("template_id"):
            keys["template_id"].add(q["template_id"])
        keys["sql"].add(normalize_sql(q["golden_sql"]))
        keys["question"].add(q["question"].strip().lower())
        keys["result"].add(_result_key(q["golden_plan"].get("views", []), q["expected"]))
    return keys


def _split_of(template_id: str, validation_share: float) -> str:
    bucket = int(hashlib.sha1(template_id.encode("utf-8")).hexdigest(), 16) % 1000
    return "validation" if bucket < validation_share * 1000 else "train"


def build_finetune_data(layer: SemanticLayer, warehouse_path=DEFAULT_PATH, questions_path="evals/questions.jsonl",
                        out_dir="data/finetune", *, seed: int = 42, max_pairs: int = 5000,
                        validation_share: float = 0.1, top_n=(3, 5)) -> dict:
    """Generate, execute, de-leak, split and write the pairs; return a summary."""
    test = load_questions(questions_path, split="test") if Path(questions_path).exists() else []
    if not Path(questions_path).exists():
        logger.warning("%s not found: no leakage filtering against test questions", questions_path)
    blocked = leakage_keys(test)
    dropped = Counter()
    pairs = []
    con = connect(warehouse_path)
    try:
        templates = all_templates(layer, con, top_n)
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(templates))
        for idx in order:
            template = templates[idx]
            if len(pairs) >= max_pairs:
                dropped["over_max_pairs"] += 1
                continue
            if template.template_id in blocked["template_id"] or normalize_sql(template.sql) in blocked["sql"]:
                dropped["test_template_or_sql"] += 1
                continue
            try:
                result = run_query(con, template.sql)
            except Exception:  # noqa: BLE001 - a template that does not run is simply not kept
                dropped["sql_error"] += 1
                continue
            if result["row_count"] == 0 or all(v is None for row in result["rows"] for v in row):
                dropped["empty_result"] += 1
                continue
            if _result_key(template.views, result) in blocked["result"]:
                dropped["test_result"] += 1
                continue
            split = _split_of(template.template_id, validation_share)
            for question in _questions(template):
                if question.strip().lower() in blocked["question"]:
                    dropped["test_question_text"] += 1
                    continue
                pair_id = "ft-" + hashlib.sha1(f"{template.template_id}|{question}".encode()).hexdigest()[:12]
                pairs.append({"id": pair_id, "question": question, "schema_context_views": list(template.views),
                              "sql": template.sql, "template_id": template.template_id, "split": split})
    finally:
        con.close()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs.sort(key=lambda p: p["id"])
    for split in ("train", "validation"):
        with open(out_dir / f"{split}.jsonl", "w", encoding="utf-8", newline="\n") as fh:
            for pair in pairs:
                if pair["split"] == split:
                    record = {k: pair[k] for k in ("id", "question", "schema_context_views", "sql", "template_id")}
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    info = {
        "pairs": len(pairs),
        "templates": len({p["template_id"] for p in pairs}),
        "by_split": dict(Counter(p["split"] for p in pairs)),
        "by_kind": dict(Counter(p["template_id"].split("|")[0] for p in pairs)),
        "by_view": dict(Counter(p["schema_context_views"][0] for p in pairs)),
        "dropped": dict(dropped),
        "test_questions_checked": len(test),
        "seed": seed,
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(info, fh, indent=2)
        fh.write("\n")
    return info


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description="Generate question -> SQL fine-tuning pairs.")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--warehouse", default=None)
    parser.add_argument("--questions", default=None)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    params = load_params(args.params)
    s = params.get("finetune_data", {})
    info = build_finetune_data(
        load_semantic_layer(),
        args.warehouse or params.get("warehouse", {}).get("path", DEFAULT_PATH),
        args.questions or params.get("golden", {}).get("out", "evals/questions.jsonl"),
        args.out_dir or s.get("out_dir", "data/finetune"),
        seed=s.get("seed", 42), max_pairs=s.get("max_pairs", 5000),
        validation_share=s.get("validation_share", 0.1), top_n=tuple(s.get("top_n", (3, 5))),
    )
    print(json.dumps(info, indent=2))
    return info


if __name__ == "__main__":  # pragma: no cover
    main()
