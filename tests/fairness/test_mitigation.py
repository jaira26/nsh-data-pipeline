"""Mitigation: pair requests for weak slices, a guard review for roles, golden questions for small slices."""
from nsh_pipeline.fairness import gate, mitigation
from tests.fairness.conftest import records

SETTINGS = {"max_gap_pts": 15, "min_slice_size": 5, "alpha": 0.05,
            "mitigation": {"pairs_per_wrong_answer": 20, "max_examples": 3}}


def question(qid, views, metrics, dimensions=(), template_id=None):
    return {"id": qid, "golden_plan": {"views": list(views), "metrics": list(metrics), "dimensions": list(dimensions)},
            "template_id": template_id}


def audit_rows(by_dimension):
    return gate.audit(by_dimension, SETTINGS)["rows"]


def test_flagged_slice_gets_a_required_pair_request():
    answers = records("a", 10, 2, domain="claims") + records("b", 20, 20, domain="cards")
    questions = {f"a{i:02d}": question(f"a{i:02d}", ["claims_view"], ["claim_count"], ["status"],
                                       "by_dim|claims_view|claim_count|status" if i % 2 else None) for i in range(10)}
    plan = mitigation.mitigation(audit_rows({"domain": answers}), questions, SETTINGS)
    assert plan["method"] == "extra_finetuning_pairs" and plan["pairs_per_wrong_answer"] == 20
    [request] = plan["requests"]
    assert request | {"p_value": None} == {
        "dimension": "domain", "slice": "claims", "priority": "required", "gap_pts": 80.0, "p_value": None,
        "wrong_answers": 8, "example_question_ids": ["a02", "a03", "a04"], "action": "extra_finetuning_pairs",
        "extra_pairs": 160, "views": ["claims_view"], "metrics": ["claim_count"], "plan_dimensions": ["status"],
        "template_ids": ["by_dim|claims_view|claim_count|status"]}


def test_watch_slices_are_suggested_after_flagged_ones():
    answers = (records("a", 10, 2, domain="claims") + records("w", 6, 4, domain="billing")
               + records("b", 40, 40, domain="cards"))
    requests = mitigation.pair_requests(audit_rows({"domain": answers}), {}, SETTINGS["mitigation"])
    assert [(r["slice"], r["priority"]) for r in requests] == [("claims", "required"), ("billing", "suggested")]
    assert requests[1]["extra_pairs"] == 40 and requests[1]["views"] == []       # unknown ids: no plan details


def test_a_weak_role_asks_for_a_guard_review_not_pairs():
    answers = records("c", 20, 5, role="client") + records("i", 20, 20, role="internal")
    [request] = mitigation.pair_requests(audit_rows({"role": answers}), {}, SETTINGS["mitigation"])
    assert request["action"] == "review_guard_rewrite" and request["extra_pairs"] is None
    assert "prompt has no role" in request["reason"] and len(request["example_question_ids"]) == 3


def test_small_question_slices_ask_for_golden_questions_only():
    rows = audit_rows({"segment": records("n", 30, 30, segment="none") + records("v", 2, 2, segment="vip"),
                       "role": records("c", 3, 3, role="client") + records("i", 30, 30, role="internal")})
    assert mitigation.golden_requests(rows, 5) == [
        {"dimension": "segment", "slice": "vip", "questions": 2, "more_needed": 3}]
    assert mitigation.pair_requests(rows, {}, SETTINGS["mitigation"]) == []
