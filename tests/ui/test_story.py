"""The "How it got here" panel: chapters built from the /ask response, in plain English and escaped."""
import json
from pathlib import Path

from nsh_pipeline.ui import theme
from nsh_pipeline.ui.compose import compose
from nsh_pipeline.ui.story import chapters, ms_text, story_html

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = json.loads((ROOT / "docs/examples/answer_trace.json").read_text())
CHECKS = [{"rule_id": "GUARD-READONLY-001", "label": "read-only SELECT", "status": "passed"},
          {"rule_id": "GUARD-TENANT-001", "label": "tenant filter injected", "status": "applied"},
          {"rule_id": "RESULT-PROVISIONAL-001", "label": "last 30 days provisional", "status": "warning"}]


def ok_answer(**extra):
    return {"status": "ok", "model": "nsh-sql", "engine": "nl2sql", "data_version": "data-v2.0",
            "columns": ["service_category", "denial_rate"],
            "rows": [["Medical", 0.079], ["Dental", 0.173], ["Vision", 0.15], ["Drugs & Medicine", 0.067]],
            "row_count": 4, "chart": {"type": "bar", "x": "service_category", "y": ["denial_rate"]},
            "sql": "SELECT 1", "checks": CHECKS, "confidence": "high", "confidence_reasons": ["every check passed"],
            "trace": EXAMPLE["steps"], "definitions": EXAMPLE["definitions"],
            "plan": {"views": ["swipes_view"], "metrics": ["denial_rate"], "dimensions": ["service_category"],
                     "filters": [], "time_range": None, "order_by": ["denial_rate desc"]}, **extra}


def titles(found):
    return [c["title"] for c in found]


def test_a_repaired_answer_tells_every_step_in_order():
    answer = ok_answer()
    found = chapters(answer, compose(answer))
    assert titles(found) == ["Understood the question", "Wrote the SQL", "Planned the calculation",
                             "Checked it before running", "Ran it on the warehouse", "Chose how to show it",
                             "Confidence: High"]
    wrote = found[1]
    assert wrote["tone"] == "fix" and "2 attempts" in wrote["sub"]
    assert [tone for tone, _ in wrote["items"]] == ["ok", "bad", "fix", "ok"]
    assert "Unknown column" in wrote["items"][1][1] and "Sent it back to be fixed" in wrote["items"][2][1]
    understood = " ".join(html for _, html in found[0]["items"])
    assert "denial rate" in understood and "<b><code>swipes_view</code></b>" in understood and "3 similar" in understood
    checked = found[3]
    assert "added your client filter" in checked["sub"]
    assert checked["items"] == [("ok", "Passed: read-only SELECT"), ("fix", "<b>tenant filter injected</b>"),
                                ("warn", "<b>last 30 days provisional</b>")]
    shown = " ".join(html for _, html in found[5]["items"])
    assert "ranked bar" in shown and "diverging bar" in shown and "4 rows" in found[5]["sub"]


def test_repeated_glossary_terms_are_shown_once():
    terms = [{"term": "client", "maps_to": "clients_view", "definition": "An employer"},
             {"term": "client", "maps_to": "clients_view", "definition": "An employer NSH serves"}]
    found = chapters(ok_answer(definitions={"metrics": [], "views": [], "terms": terms}))
    assert found[0]["sub"] == "Matched 1 business term from the glossary"


def test_the_golden_stand_in_has_no_trace_but_still_explains_the_plan():
    answer = ok_answer(trace=[], engine="golden", definitions={"metrics": [], "views": [], "terms": []})
    found = chapters(answer, compose(answer))
    assert titles(found)[0] == "Wrote the SQL" and "stored SQL" in found[0]["sub"]
    assert "Planned the calculation" in titles(found) and "Confidence: High" in titles(found)
    plan_items = " ".join(html for _, html in found[1]["items"])
    assert "Split by <code>service_category</code>" in plan_items and "every date" in plan_items


def test_answers_that_stop_end_with_the_reason():
    clarify = chapters({"status": "clarify", "clarification": "By denial rate or volume?",
                        "trace": EXAMPLE["steps"][:2]})
    assert titles(clarify)[-1] == "Asked you to clarify" and clarify[-1]["tone"] == "stop"
    refused = chapters({"status": "refused", "reasons": ["changing data is not allowed"],
                        "checks": [{"rule_id": "GUARD-READONLY-001", "label": "read-only SELECT",
                                    "status": "blocked"}]})
    assert titles(refused) == ["Checked it before running", "Refused"] and refused[0]["tone"] == "fail"
    failed = chapters({"status": "failed", "error": "no valid SQL after 2 attempts"})
    assert titles(failed) == ["Could not answer"] and "2 attempts" in failed[0]["sub"]
    assert chapters({}) == [] and story_html({}) == ""


def test_the_panel_escapes_engine_text_and_numbers_the_chapters():
    hostile = {"metrics": [], "views": [], "terms": [{"term": "<script>x</script>", "definition": "<b>bad</b>",
                                                     "maps_to": "v.c"}]}
    html = story_html(ok_answer(definitions=hostile))
    assert "<script>x" not in html and "&lt;script&gt;" in html and "&lt;b&gt;bad" in html
    assert 'class="trace story" open' in html and '<span class="dot">1</span>' in html
    assert theme.story([{"title": "T", "ms": 1500, "items": [("odd", "x")]}]).count("1.5 s") == 1
    assert ms_text(0.4) == "" and ms_text(45) == "45 ms" and ms_text(2300) == "2.3 s"
