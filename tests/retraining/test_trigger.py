from datetime import datetime, timedelta, timezone

import pytest

from nsh_pipeline.retraining import trigger
from tests.retraining.conftest import PERIOD, decision, write_decision

NOW = datetime(2026, 12, 2, 9, tzinfo=timezone.utc)
SETTINGS = trigger.retraining_settings({"retraining": {"cooldown_days": 3, "max_runs_per_week": 2,
                                                        "min_labels": 500}})


def started(days_ago: float, period="2025-06", version="v0") -> dict:
    return {"at": (NOW - timedelta(days=days_ago)).isoformat(), "action": "retrain", "period": period,
            "model_version": version}


def test_no_retrain_requested_is_a_skip_even_when_forced():
    for force in (False, True):
        result = trigger.evaluate_trigger(decision(retrain=False), [], SETTINGS, now=NOW, force=force)
        assert result.action == trigger.SKIP and result.guard is None


def test_retrain_with_reasons_when_no_guard_blocks():
    result = trigger.evaluate_trigger(decision(), [started(10)], SETTINGS, now=NOW)
    assert result.action == trigger.RETRAIN and result.period == PERIOD and result.model_version == "v1"
    assert "pr_auc 0.18 < 0.20" in result.detail and len(result.reasons) == 2


@pytest.mark.parametrize("labels, label_count", [(120, None), (False, None), (True, 10), (None, 499)])
def test_too_few_labels_defers(labels, label_count):
    result = trigger.evaluate_trigger(decision(labels=labels), [], SETTINGS, now=NOW, label_count=label_count)
    assert (result.action, result.guard) == (trigger.DEFER, "too_few_labels")


def test_unknown_label_count_does_not_block():
    assert trigger.evaluate_trigger(decision(labels=None), [], SETTINGS, now=NOW).action == trigger.RETRAIN


def test_same_period_and_production_is_retrained_once():
    history = [started(5, period=PERIOD, version="v1")]
    assert trigger.evaluate_trigger(decision(), history, SETTINGS, now=NOW).guard == "already_done"
    # a new production model on the same period may be retrained again
    assert trigger.evaluate_trigger(decision(version="v2"), history, SETTINGS, now=NOW).action == trigger.RETRAIN


def test_cooldown_defers_until_it_has_passed():
    assert trigger.evaluate_trigger(decision(), [started(2.9)], SETTINGS, now=NOW).guard == "cooldown"
    assert trigger.evaluate_trigger(decision(), [started(3.1)], SETTINGS, now=NOW).action == trigger.RETRAIN


def test_weekly_limit_counts_the_last_seven_days():
    settings = {**SETTINGS, "cooldown_days": 0}
    assert trigger.evaluate_trigger(decision(), [started(1), started(6)], settings, now=NOW).guard == "weekly_limit"
    assert trigger.evaluate_trigger(decision(), [started(1), started(8)], settings, now=NOW).action == trigger.RETRAIN


def test_only_started_retrains_count_for_the_guards():
    history = [{**started(0.1), "action": "outcome"}, {**started(0.1), "action": "defer"}]
    assert trigger.evaluate_trigger(decision(), history, SETTINGS, now=NOW).action == trigger.RETRAIN


def test_force_skips_every_guard():
    history = [started(0.1, period=PERIOD, version="v1"), started(0.2)]
    result = trigger.evaluate_trigger(decision(labels=0), history, SETTINGS, now=NOW, force=True)
    assert result.action == trigger.RETRAIN and result.detail.startswith("forced")


def test_settings_defaults_and_validation():
    assert trigger.retraining_settings({})["cooldown_days"] == trigger.DEFAULTS["cooldown_days"]
    with pytest.raises(ValueError, match="cooldown_days"):
        trigger.retraining_settings({"retraining": {"cooldown_days": -1}})


def test_history_round_trip_and_naive_timestamps(tmp_path):
    path = tmp_path / "h" / "history.jsonl"
    assert trigger.read_history(path) == []
    trigger.append_history(path, {"at": "2026-12-01T09:00:00", "action": "retrain"})
    trigger.append_history(path, {"at": "2026-12-01T10:00:00Z", "action": "outcome"})
    history = trigger.read_history(path)
    assert [e["action"] for e in history] == ["retrain", "outcome"]
    assert trigger.parse_time(history[0]["at"]).tzinfo is not None


def test_read_decision(tmp_path):
    write_decision(tmp_path, decision())
    assert trigger.read_decision(PERIOD, tmp_path / "reports" / "monitoring")["retrain"] is True
    with pytest.raises(FileNotFoundError, match="run monitoring"):
        trigger.read_decision("2025-08", tmp_path / "reports" / "monitoring")
