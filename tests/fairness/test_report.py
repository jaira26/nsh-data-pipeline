"""The Markdown summary: verdict, table, requests and notes from a known audit."""
from nsh_pipeline.fairness import gate, report
from nsh_pipeline.fairness.run import build_report
from nsh_pipeline.guard.tenants import UserContext
from tests.fairness.conftest import records

SETTINGS = {"max_gap_pts": 15, "min_slice_size": 5, "alpha": 0.05,
            "mitigation": {"pairs_per_wrong_answer": 20, "max_examples": 2},
            "segment_columns": {"state": "state"}, "phrasing": {"max_short_words": 9}}
INTERNAL = UserContext("internal.analyst@example.com", "internal")
CLIENT = UserContext("client.one@example.com", "client", ("a1",))


def labelled(prefix, n, correct, **slices):
    return [{**r, "difficulty": "hard" if slices.get("phrasing") == "long" else "easy"}
            for r in records(prefix, n, correct, **slices)]


def known_report(primary, role):
    by_dimension = {"domain": primary, "segment": primary, "role": role, "phrasing": primary}
    audit = gate.audit(by_dimension, SETTINGS)
    return build_report(audit, SETTINGS, splits=["test"], model_name="nl2sql", primary=primary, role_records=[],
                        questions=[], golden_user=INTERNAL, role_users=[CLIENT], eligible=["x"] * 10,
                        excluded={"q9": "golden result empty"}, plant=None, plant_ids=[])


def test_failed_gate_lists_flagged_slices_and_requests():
    primary = (labelled("a", 10, 2, domain="claims", segment="none", phrasing="long")
               + labelled("b", 30, 30, domain="cards", segment=["none"], phrasing="short")
               + labelled("v", 2, 2, domain="cards", segment="state", phrasing="short"))
    role = labelled("i", 10, 10, role="internal") + labelled("c", 10, 2, role="client")
    text = report.markdown(known_report(primary, role))
    assert "**Fairness gate FAILED**" in text and "domain=claims" in text
    assert "| Domain | claims | 10 | 20% |" in text and "**FLAGGED**" in text
    assert "**160 extra pairs** (20 per wrong answer x 8) like `a02`, `a03`" in text
    assert "role `client`" in text and "review the guard's tenant rewrite" in text
    assert "segment `state` has 2, needs 3 more" in text
    assert "| Client segment | none | 40 |" in text and "rest too small" in text
    assert "Left out of the role comparison (1): `q9`" in text
    assert "Phrasing overlaps difficulty: 10 of 10 long questions are hard" in text


def test_passed_gate_without_gaps():
    primary = labelled("b", 12, 12, domain="cards", segment="none", phrasing="short")
    text = report.markdown(known_report(primary, labelled("i", 6, 6, role="internal")))
    assert "**Fairness gate passed**" in text and "Largest gap: none" in text
    assert "no extra pairs are requested" in text and "['broker'] not measured" in text
