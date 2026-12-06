"""Mitigation for a weak slice: a listed request for extra fine-tuning pairs (not reweighting).

Every slice whose gap is above the limit gets a request: ``required`` when the slice is flagged (the gate fails
until the gap closes), ``suggested`` when it is on watch (gap above the limit, not significant). Per request:

    extra_pairs           pairs_per_wrong_answer x wrong answers in the slice
    example_question_ids  up to max_examples of the slice's wrongly answered questions
    views, metrics, plan_dimensions, template_ids   what those questions' golden plans use: what the pairs cover

The examples are test questions, and finetune_data drops any pair that shares a test question's template, SQL,
text or result (no leakage), so the request is for more pairs LIKE them, never for the questions themselves.

Role is the exception: the engine's prompt never contains the asking user's role or clients (only the guard's
tenant rewrite and small-cell suppression differ between roles), so pairs cannot target a role. A weak role slice
gets ``action: review_guard_rewrite`` with the same examples and no pair count.

A question-level slice with fewer answers than min_slice_size cannot be judged at all; ``golden_requests`` lists
how many more golden questions it needs (for the golden question set, not for fine-tuning).
"""
from __future__ import annotations

from nsh_pipeline.fairness.slices import QUESTION_DIMENSIONS

REQUEST_STATUSES = {"flagged": "required", "watch": "suggested"}


def _plan_values(questions: list[dict], key: str) -> list[str]:
    values = set()
    for q in questions:
        value = (q.get("golden_plan") or {}).get(key) or []
        values.update(str(v) for v in (value if isinstance(value, list) else [value]))
    return sorted(values)


def pair_request(row: dict, questions_by_id: dict[str, dict], settings: dict) -> dict:
    """The request for one weak slice row (status flagged or watch)."""
    examples = row["wrong_ids"][: int(settings["max_examples"])]
    wrong = [questions_by_id[qid] for qid in row["wrong_ids"] if qid in questions_by_id]
    request = {"dimension": row["dimension"], "slice": row["slice"], "priority": REQUEST_STATUSES[row["status"]],
               "gap_pts": row["gap_pts"], "p_value": row["p_value"], "wrong_answers": row["n"] - row["correct"],
               "example_question_ids": examples}
    if row["dimension"] == "role":
        return {**request, "action": "review_guard_rewrite", "extra_pairs": None,
                "reason": "the prompt has no role: the gap comes from the tenant rewrite or small-cell suppression"}
    return {**request, "action": "extra_finetuning_pairs",
            "extra_pairs": int(settings["pairs_per_wrong_answer"]) * request["wrong_answers"],
            "views": _plan_values(wrong, "views"), "metrics": _plan_values(wrong, "metrics"),
            "plan_dimensions": _plan_values(wrong, "dimensions"),
            "template_ids": sorted({str(q["template_id"]) for q in wrong if q.get("template_id")})}


def pair_requests(rows: list[dict], questions_by_id: dict[str, dict], settings: dict) -> list[dict]:
    """Requests for every flagged (first) or watch slice, largest gap first within each priority."""
    weak = [row for row in rows if row["status"] in REQUEST_STATUSES]
    weak.sort(key=lambda row: (row["status"] != "flagged", -row["gap_pts"], row["dimension"], row["slice"]))
    return [pair_request(row, questions_by_id, settings) for row in weak]


def golden_requests(rows: list[dict], min_slice_size: int) -> list[dict]:
    """Question-level slices too small to judge: how many more golden questions each needs."""
    return [{"dimension": row["dimension"], "slice": row["slice"], "questions": row["n"],
             "more_needed": int(min_slice_size) - row["n"]}
            for row in rows if row["dimension"] in QUESTION_DIMENSIONS and row["n"] < int(min_slice_size)]


def mitigation(rows: list[dict], questions_by_id: dict[str, dict], settings: dict) -> dict:
    mitigation_settings = settings["mitigation"]
    return {"method": "extra_finetuning_pairs",
            "pairs_per_wrong_answer": int(mitigation_settings["pairs_per_wrong_answer"]),
            "requests": pair_requests(rows, questions_by_id, mitigation_settings),
            "golden_requests": golden_requests(rows, settings["min_slice_size"])}
