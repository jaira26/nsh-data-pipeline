"""Chart choice per result shape, and summaries whose numbers all come from the table."""
import pytest

from nsh_pipeline.api.presentation import choose_chart, column_kinds, fmt, present, summarize, unsupported_numbers


@pytest.mark.parametrize("columns, rows, expected", [
    (["swipe_count"], [[16431]], "metric"),
    (["swipe_count", "denial_rate"], [[16431, 0.093]], "metric"),
    (["service_month", "denial_rate"], [["2025-04", 0.09], ["2025-05", 0.1]], "line"),
    (["state", "denial_rate"], [["CA", 0.1], ["OR", 0.08]], "bar"),
    (["state", "denial_rate", "approval_rate"], [["CA", 0.1, 0.8], ["OR", 0.08, 0.9]], "grouped_bar"),
    (["state", "swipes", "denial_rate"], [["CA", 10, 0.1], ["OR", 20, 0.08]], "table"),          # mixed units
    (["state", "carrier", "denial_rate"], [["CA", "Aetna", 0.1], ["OR", "Cigna", 0.2]], "table"),  # two categories
    (["carrier", "avg_monthly_premium_usd"], [["Anthem", 717.2]], "metric"),                      # one labelled row
    (["ticket_type", "avg_days_to_close"], [["Claim", 1.48], ["Other", 2.1]], "bar"),             # days = number
    (["month", "member_months", "premium_usd", "medical_loss_ratio"],
     [["2025-01-01", 951, 650441.45, 0.09], ["2025-02-01", 960, 655000.0, 0.1]], "table"),       # MLR: mixed units
    (["month", "premium_usd", "claims_paid_usd"], [["2025-01-01", 10.0, 5.0], ["2025-02-01", 11.0, 6.0]], "line"),
    (["service_month", "swipes"], [[5, 100], [6, 120]], "line"),                                  # month numbers
    (["client_id", "swipes"], [[f"C{i}", i] for i in range(40)], "table"),      # too many bars
    (["state", "denial_rate"], [], "none"),
])
def test_chart_type_follows_the_result_shape(columns, rows, expected):
    assert choose_chart(columns, rows)["type"] == expected


def test_column_kinds_and_formatting():
    kinds = column_kinds(["period", "state", "paid_usd"], [["2025-06", "CA", 10.5]])
    assert kinds == {"period": "time", "state": "category", "paid_usd": "number"}
    kinds = column_kinds(["service_month", "member_months", "avg_days_to_close", "quarter"],
                         [[6, 951, 1.5, "2025-Q2"]])
    assert kinds == {"service_month": "time", "member_months": "number", "avg_days_to_close": "number",
                     "quarter": "time"}
    assert fmt("denial_rate", 0.1423) == "14.2%" and fmt("paid_usd", 1234.5) == "$1,234.50"
    assert fmt("swipe_count", 16431) == "16,431" and fmt("avg_age", 41.337) == "41.34" and fmt("x", None) == "None"
    assert fmt("month", "2025-06-01") == "Jun 2025" and fmt("month", "2025-06") == "Jun 2025"
    assert fmt("day", "2025-06-15") == "2025-06-15" and fmt("code", "2025-13") == "2025-13"


def test_summaries_quote_only_table_values():
    cases = [
        (["swipe_count"], [[16431]]),
        (["state", "denial_rate"], [["CA", 0.142], ["OR", 0.081], ["WA", 0.1]]),
        (["service_month", "paid_usd"], [["2025-05", 1200.0], ["2025-04", 1000.0]]),
        (["state", "carrier", "denial_rate"], [["CA", "Aetna", 0.1]]),
    ]
    for columns, rows in cases:
        chart, summary = present(columns, rows, len(rows))
        assert unsupported_numbers(summary, columns, rows, len(rows)) == set(), summary
    assert present(["swipe_count"], [[16431]], 1)[1] == "Swipe count: 16,431."
    assert present(["carrier", "avg_monthly_premium_usd"], [["Anthem", 717.2]], 1)[1] == \
        "Anthem: avg monthly premium usd: $717.20."
    line = present(["service_month", "paid_usd"], [["2025-05", 1200.0], ["2025-04", 1000.0]], 2)[1]
    assert line == "Paid usd went from $1,000.00 in Apr 2025 to $1,200.00 in May 2025 (2 periods)."


def test_numbers_in_text_check_catches_an_invented_number():
    columns, rows = ["state", "denial_rate"], [["CA", 0.142], ["OR", 0.081]]
    assert unsupported_numbers("Denial rate is 14.2% in CA.", columns, rows, 2) == set()
    assert unsupported_numbers("Denial rate is 19.7% in CA.", columns, rows, 2) == {"19.7"}
    assert unsupported_numbers("Top 5 states", ["top_5_states"], [], 0) == set()  # structure, not data


def test_time_table_summary_follows_the_headline_measure():
    columns = ["month", "member_months", "premium_usd", "medical_loss_ratio"]
    rows = [["2025-01-01", 951, 650441.45, 0.0926], ["2025-02-01", 1008, 686249.03, 0.0895]]
    chart, summary = present(columns, rows, 2)
    assert chart["type"] == "table"
    assert summary == "Medical loss ratio went from 9.3% in Jan 2025 to 8.9% in Feb 2025; 2 rows."
    assert unsupported_numbers(summary, columns, rows, 2) == set()


def test_summary_edge_cases():
    assert summarize(["state", "denial_rate"], [["CA", 0.1]], 1, {"type": "bar", "x": "state", "y": ["denial_rate"]}) \
        == "Denial rate for CA: 10.0%."
    assert summarize(["state", "denial_rate"], [["CA", None]], 1,
                     {"type": "bar", "x": "state", "y": ["denial_rate"]}) == "1 rows."
    # a missing value: no count that the table does not contain
    gap = summarize(["month", "share"], [["2025-01", 0.1], ["2025-02", None], ["2025-03", 0.2]], 3,
                    {"type": "line", "x": "month", "y": ["share"]})
    assert gap == "Share went from 10.0% in Jan 2025 to 20.0% in Mar 2025."
    assert summarize([], [], 0, {"type": "none"}) == "The query returned no rows."
    assert summarize(["a", "b", "c"], [[1, 2, 3]], 1, {"type": "table"}) == "1 rows."


def test_a_trend_split_by_category_is_summarized_at_the_latest_period():
    rows = [[t, m, v] for t, values in (("Fully Insured", (0.112, 0.077)), ("Level-Funded", (0.09, 0.040)),
                                         ("Self-Funded", (0.1, 0.045))) for m, v in zip(("2025-05-01", "2025-06-01"),
                                                                                         values)]
    chart, summary = present(["client_type", "month", "medical_loss_ratio"], rows, len(rows))
    assert chart["type"] == "table"
    assert summary == ("In Jun 2025, medical loss ratio was highest for Fully Insured (7.7%) and lowest for "
                       "Level-Funded (4.0%); 6 rows.")
