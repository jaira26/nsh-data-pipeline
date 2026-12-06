"""Slice derivation: phrasing, client segment from the golden SQL, roles from the configured users."""
import pytest

from nsh_pipeline.fairness import slices
from nsh_pipeline.semantic.golden import load_questions

SEGMENTS = {"state": "state", "group_size": "group_size_bucket", "vip": "is_vip"}
SETTINGS = {"segment_columns": SEGMENTS, "phrasing": {"max_short_words": 9}}


@pytest.mark.parametrize("question, expected", [
    ("How many card swipes were there in total?", "short"),                       # 8 words
    ("What is the swipe denial rate by service category?", "short"),              # 9 words: the limit
    ("What is the swipe denial rate for each service category?", "long"),         # 10 words
])
def test_phrasing_by_word_count(question, expected):
    assert slices.phrasing_of(question, 9) == expected


@pytest.mark.parametrize("sql, expected", [
    ("SELECT COUNT(*) FROM swipes_view", ["none"]),
    ("SELECT c.state, COUNT(*) FROM swipes_view s JOIN clients_view c USING (client_id) GROUP BY c.state", ["state"]),
    ("SELECT COUNT(*) FROM clients_view WHERE state = 'CA' AND group_size_bucket = '1-9'", ["state", "group_size"]),
    ("SELECT state, AVG(CASE WHEN is_vip THEN 1.0 ELSE 0.0 END) AS vip_share FROM members_view GROUP BY 1",
     ["state", "vip"]),
    ("SELECT SUM(group_size) AS employees FROM clients_view", ["none"]),          # group size, not the bucket
    ("SELECT COUNT(*) FROM tickets_view_qs WHERE subject = 'state'", ["none"]),   # a string, not a column
])
def test_segments_come_from_columns_the_golden_sql_references(sql, expected):
    assert slices.segments_of(sql, SEGMENTS) == expected


def test_segment_columns_are_checked_against_the_semantic_layer(layer):
    slices.check_segment_columns(SEGMENTS, layer)
    with pytest.raises(ValueError, match="not in the semantic layer"):
        slices.check_segment_columns({**SEGMENTS, "tier": "vip_tier"}, layer)
    with pytest.raises(ValueError, match="empty"):
        slices.check_segment_columns({}, layer)
    with pytest.raises(ValueError, match="reserved"):
        slices.check_segment_columns({"none": "state"}, layer)


def test_question_slices_on_the_golden_questions(questions_path):
    questions = {q["id"]: q for q in load_questions(questions_path)}
    assert slices.question_slices(questions["q068"], SETTINGS) == {
        "domain": ["eligibility"], "segment": ["state", "vip"], "phrasing": ["long"]}   # 10 words
    assert slices.question_slices(questions["q001"], SETTINGS)["segment"] == ["none"]
    every = [slices.question_slices(q, SETTINGS) for q in questions.values()]
    assert all(set(s) == set(slices.QUESTION_DIMENSIONS) and s["segment"] for s in every)


def test_known_users_merge_guard_tenants_and_api_users(repo_params):
    users = slices.known_users(repo_params)
    assert users["internal.analyst@example.com"].role == "internal"          # guard.tenants
    assert users["analyst@example.com"].role == "internal"                   # api.users
    assert users["client.one@example.com"].client_ids == ("a00000000000000000000001",)
    assert slices.role_of("Broker.North@example.com", users) == "broker"
    with pytest.raises(ValueError, match="not in api.users"):
        slices.role_of("nobody@example.com", users)


@pytest.mark.parametrize("entry, message", [({"role": "admin"}, "role 'admin'"), ({"role": "broker"}, "client_ids")])
def test_bad_users_are_rejected(entry, message):
    with pytest.raises(ValueError, match=message):
        slices.known_users({"api": {"users": {"x@example.com": entry}}})


def test_label_adds_role_and_all_four_dimensions(repo_params):
    users = slices.known_users(repo_params)
    labelled = slices.label({"id": "q1", "user": "client.one@example.com", "match": True},
                            {"domain": ["cards"], "segment": ["none"], "phrasing": ["short"]}, users)
    assert labelled["role"] == "client" and set(labelled["slices"]) == set(slices.DIMENSIONS)
    assert labelled["slices"]["role"] == ["client"]
