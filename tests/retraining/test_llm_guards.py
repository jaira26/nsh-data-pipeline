"""LLM retrain guards: cooldown, weekly limit and new golden questions; only started jobs count."""
import json
from datetime import datetime, timedelta, timezone

from nsh_pipeline.retraining import llm_guards

NOW = datetime(2026, 12, 6, 12, tzinfo=timezone.utc)
SETTINGS = {"cooldown_days": 7, "max_runs_per_week": 1, "min_new_golden_questions": 10}


def entry(days_ago, result="submitted", n_questions=200):
    return {"at": (NOW - timedelta(days=days_ago)).isoformat(), "result": result, "n_questions": n_questions}


def test_first_retrain_is_allowed_with_enough_questions():
    assert llm_guards.check([], SETTINGS, 200, NOW) == {"allowed": True, "reasons": [], "new_golden_questions": 200}
    assert not llm_guards.check([], SETTINGS, 5, NOW)["allowed"]


def test_cooldown_weekly_limit_and_new_questions():
    blocked = llm_guards.check([entry(2)], SETTINGS, 205, NOW)
    assert not blocked["allowed"] and blocked["new_golden_questions"] == 5
    assert [r.split(":")[0].split(" ")[0] for r in blocked["reasons"]] == ["cooldown", "weekly", "only"]
    assert llm_guards.check([entry(8)], SETTINGS, 220, NOW)["allowed"]


def test_deferred_decisions_do_not_start_the_cooldown():
    history = [entry(1, "deferred"), entry(0, "blocked")]
    assert llm_guards.check(history, SETTINGS, 200, NOW)["allowed"]


def test_record_and_cli(tmp_path, monkeypatch, capsys):
    history, questions = tmp_path / "h.jsonl", tmp_path / "q.jsonl"
    questions.write_text("\n".join("{}" for _ in range(12)) + "\n")
    monkeypatch.setattr(llm_guards, "load_params", lambda path: {"llm_retraining": SETTINGS})
    assert llm_guards.main(["check", "--history", str(history), "--questions", str(questions)]) == 0
    assert json.loads(capsys.readouterr().out)["allowed"] is True
    llm_guards.main(["record", "--history", str(history), "--questions", str(questions), "--result", "submitted",
                     "--period", "2025-05"])
    capsys.readouterr()
    assert llm_guards.read_history(history)[0]["n_questions"] == 12
    llm_guards.main(["check", "--history", str(history), "--questions", str(questions)])
    assert json.loads(capsys.readouterr().out)["allowed"] is False
