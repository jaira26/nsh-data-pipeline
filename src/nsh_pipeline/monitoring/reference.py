"""The training-data window drift is measured against (guidelines 5.2: drift vs the training distribution).

    window = llm_reference_window(params, model_card="models/llm/model_card.json")
    window -> {"start": "2024-07-01" | None, "end": "2025-02-28", "source": "..."}

Resolution order (decision 131):
    1. the production model's card (``--model-card``, else params monitoring.llm.model_card when the file exists):
       ``train_window: {start, end}`` (dates or YYYY-MM) or ``trained_through`` (date or YYYY-MM)
    2. params monitoring.reference_through (YYYY-MM or date), with optional monitoring.reference_start
The month being monitored is never part of its own reference: the window ends at the latest on the day before it.
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd


class TrainingWindowError(ValueError):
    """No training window can be found."""


def _as_date(value, *, end: bool) -> date:
    """'2025-02' -> 2025-02-01 (start) or 2025-02-28 (end); '2025-02-14' -> that day."""
    text = str(value).strip()
    if len(text) == 7:
        period = pd.Period(text, freq="M")
        return (period.end_time if end else period.start_time).date()
    return date.fromisoformat(text[:10])


def _from_card(card: dict) -> tuple[date | None, date] | None:
    window = card.get("train_window") or {}
    if window.get("end"):
        start = _as_date(window["start"], end=False) if window.get("start") else None
        return start, _as_date(window["end"], end=True)
    if card.get("trained_through"):
        return None, _as_date(card["trained_through"], end=True)
    return None


def llm_reference_window(params: dict, model_card=None) -> dict:
    monitoring = params.get("monitoring") or {}
    card_path = model_card or (monitoring.get("llm") or {}).get("model_card")
    if card_path and Path(card_path).exists():
        window = _from_card(json.loads(Path(card_path).read_text(encoding="utf-8")))
        if window:
            start, end = window
            return {"start": start.isoformat() if start else None, "end": end.isoformat(),
                    "source": f"model card {Path(card_path).as_posix()}"}
        if model_card:
            raise TrainingWindowError(f"{card_path} has neither train_window.end nor trained_through")
    elif model_card:
        raise TrainingWindowError(f"--model-card {model_card} does not exist")
    if monitoring.get("reference_through"):
        start = monitoring.get("reference_start")
        return {"start": _as_date(start, end=False).isoformat() if start else None,
                "end": _as_date(monitoring["reference_through"], end=True).isoformat(),
                "source": "params.yaml monitoring.reference_through"}
    raise TrainingWindowError("no training window: give the model card a train_window, or set "
                              "monitoring.reference_through in params.yaml")


def clip_to_period(window: dict, period: str) -> dict:
    """The window, ending no later than the day before ``period`` starts."""
    first_day = pd.Period(period, freq="M").start_time.date()
    end = min(date.fromisoformat(window["end"]), first_day - timedelta(days=1))
    return {**window, "end": end.isoformat(), "clipped": end.isoformat() != window["end"]}
