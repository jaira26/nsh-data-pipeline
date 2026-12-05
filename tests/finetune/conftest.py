"""Fine-tuning fixtures: params pointing at the sample warehouse and golden questions, a few pairs, fake LLMs."""
import json

import pytest

from nsh_pipeline.nl2sql.llm import FakeLLM
from nsh_pipeline.semantic.golden import load_questions
from tests.semantic.conftest import layer, processed_sample_dir, questions_path, sample_tables, warehouse_path  # noqa: F401


@pytest.fixture
def golden(questions_path):  # noqa: F811 (the imported fixture)
    return {q["question"]: q for q in load_questions(questions_path)}


def golden_llm(golden: dict, wrong: bool = False) -> FakeLLM:
    """Answers each golden question with its golden SQL (or a wrong but valid query)."""
    def reply(messages):
        question = messages[-1]["content"]
        sql = "SELECT 42 AS answer" if wrong or question not in golden else golden[question]["golden_sql"]
        return {"action": "sql", "views": [], "sql": sql}
    return FakeLLM(reply, model="wrong" if wrong else "golden")


@pytest.fixture
def ft_params(tmp_path, warehouse_path, questions_path, golden):  # noqa: F811
    data = tmp_path / "finetune"
    data.mkdir()
    validation_q = next(q for q in golden.values() if q["split"] == "validation")
    pairs = {
        "train": [
            {"id": "ft-1", "question": "How many swipes were there?", "schema_context_views": ["swipes_view"],
             "sql": "SELECT COUNT(*) AS swipes FROM swipes_view", "template_id": "overall|swipes_view|n"},
            {"id": "ft-2", "question": "Swipes by status?", "schema_context_views": ["swipes_view"],
             "sql": "SELECT status, COUNT(*) AS n FROM swipes_view GROUP BY status", "template_id": "by_dim|s"},
            {"id": "ft-leak", "question": validation_q["question"],
             "schema_context_views": validation_q["golden_plan"]["views"], "sql": validation_q["golden_sql"],
             "template_id": "leak"},
        ],
        "validation": [
            {"id": "ft-3", "question": "How many clients are there?", "schema_context_views": ["clients_view"],
             "sql": "SELECT COUNT(*) AS clients FROM clients_view", "template_id": "overall|clients_view|n"},
        ],
    }
    for split, rows in pairs.items():
        (data / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return {
        "warehouse": {"path": str(warehouse_path)},
        "nl2sql": {"examples": str(questions_path)},
        "model": {"mlflow": {"tracking_uri": f"sqlite:///{tmp_path / 'mlflow.db'}"}},
        "finetune": {"data_dir": str(data), "sft_dir": str(data / "sft"), "output_dir": str(tmp_path / "models"),
                     "reports_dir": str(tmp_path / "reports"), "few_shot": 1,
                     "search": [{"lora.r": 4}, {"lora.r": 8}],
                     "selection": {"latency_budget_ms": 60000, "candidates": [
                         {"name": "good", "model": "good"}, {"name": "bad", "model": "bad"}]}},
    }
