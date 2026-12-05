"""Settings, the chat examples (same prompt as the engine, no leaks, no PHI) and execution accuracy."""
import json

import pytest

from nsh_pipeline.finetune.dataset import build_sft, leaks, question_key
from nsh_pipeline.finetune.evaluate import evaluate_engine, results_match
from nsh_pipeline.finetune.settings import DEFAULTS, apply_trial, finetune_settings
from nsh_pipeline.nl2sql.engine import NL2SQLEngine
from nsh_pipeline.nl2sql.prompt import SYSTEM
from tests.finetune.conftest import golden_llm


def test_settings_merge_and_trials():
    settings = finetune_settings({"finetune": {"lora": {"r": 4}}, "model": {"mlflow": {"tracking_uri": "x"}}})
    assert settings["lora"]["r"] == 4 and settings["lora"]["alpha"] == DEFAULTS["lora"]["alpha"]
    assert settings["mlflow"]["tracking_uri"] == "x"
    trial = apply_trial(settings, {"lora.r": 32, "train.learning_rate": 1e-4})
    assert trial["lora"]["r"] == 32 and settings["lora"]["r"] == 4
    with pytest.raises(KeyError):
        apply_trial(settings, {"lora.rank": 8})


def test_examples_use_the_engine_prompt_and_drop_overlaps(ft_params, layer):
    summary = build_sft(ft_params, layer)
    train = summary["splits"]["train"]
    assert train["pairs"] == 3 and train["dropped_overlap"] == 1 and train["refusals"] >= 1
    assert train["clarifications"] >= 1 and train["examples"] == 2 + train["refusals"] + train["clarifications"]
    records = [json.loads(line) for line in open(f"{ft_params['finetune']['sft_dir']}/train.jsonl")]
    for record in records:
        messages = record["messages"]
        assert messages[0]["role"] == "system" and messages[0]["content"].startswith(SYSTEM)
        assert messages[-1]["role"] == "assistant" and json.loads(messages[-1]["content"])["action"] in (
            "sql", "refuse", "clarify")
        assert "\n  member_id " not in messages[0]["content"]          # PHI never in a prompt
    sql = [json.loads(r["messages"][-1]["content"]) for r in records]
    assert {"action", "views", "sql"} == set(next(s for s in sql if s["action"] == "sql"))


def test_unsafe_training_sql_is_rejected(ft_params, layer, tmp_path):
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "train.jsonl").write_text(json.dumps({"id": "x", "question": "q", "schema_context_views": ["swipes_view"],
                                                 "sql": "SELECT member_id FROM swipes_view"}) + "\n")
    (bad / "validation.jsonl").write_text("")
    with pytest.raises(ValueError, match="guard"):
        build_sft(ft_params, layer, data_dir=bad, out_dir=tmp_path / "out")


def test_leak_keys():
    keys = {"question": {question_key("How many swipes?")}, "sql": set(), "template": {"t1"}}
    assert leaks({"question": "how many SWIPES", "sql": "SELECT 1"}, keys)
    assert leaks({"question": "other", "sql": "SELECT 1", "template_id": "t1"}, keys)
    assert not leaks({"question": "other", "sql": "SELECT 2"}, keys)


@pytest.mark.parametrize("expected, columns, rows, tolerance, match", [
    ({"rows": [[1, "a"], [2, "b"]]}, ["x", "y"], [[2, "b"], [1, "a"]], {}, True),       # row order ignored
    ({"rows": [[1, "a"], [2, "b"]]}, ["x", "y"], [[2, "b"], [1, "a"]], {"order_matters": True}, False),
    ({"rows": [["a", 1.0]]}, ["y", "x"], [[1.0000001, "a"]], {}, True),                 # column order ignored
    ({"rows": [[0.5]]}, ["r"], [[0.51]], {"abs": 0.02}, True),
    ({"rows": [[0.5]]}, ["r"], [[0.51]], {}, False),
    ({"rows": [[1]]}, ["n"], [[1], [2]], {}, False),
    ({"rows": [[1, 2]]}, ["n"], [[1]], {}, False),
    ({"rows": []}, [], [], {}, True),
])
def test_results_match(expected, columns, rows, tolerance, match):
    assert results_match(expected, columns, rows, tolerance) is match


def test_execution_accuracy(warehouse_path, layer, golden):
    questions = [q for q in golden.values() if q["split"] == "validation"]
    perfect = evaluate_engine(NL2SQLEngine(golden_llm(golden), layer, warehouse_path), questions)
    assert perfect["accuracy"] == 1.0 and perfect["valid_sql_rate"] == 1.0 and perfect["failures"] == []
    assert perfect["questions"] == len(questions) and perfect["latency_p95_ms"] >= perfect["latency_p50_ms"]
    assert all(v == 1.0 for v in perfect["by"].values())
    wrong = evaluate_engine(NL2SQLEngine(golden_llm(golden, wrong=True), layer, warehouse_path), questions, limit=5)
    assert wrong["questions"] == 5 and wrong["accuracy"] < 1.0 and wrong["failures"]


def test_training_never_uses_the_adversarial_set():
    from nsh_pipeline.finetune.dataset import CLARIFICATIONS, REFUSALS

    adversarial = {json.loads(line)["question"] for line in open("evals/adversarial.jsonl")}
    assert not adversarial & {q for q, _ in CLARIFICATIONS + REFUSALS}
