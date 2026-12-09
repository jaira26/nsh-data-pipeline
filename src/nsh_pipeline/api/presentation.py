"""Chart choice and summary for an answer, computed from the result table only.

The numbers always come from the database, never from the LLM (task assigner, figure 1): the summary is
a template filled with values from the result, and `unsupported_numbers` is the numbers-in-text check
that rejects any summary quoting a number that is not in the table.

Chart by result shape (first rule that matches):
    no rows                                                     none
    one row with numbers                                        metric       (KPI tiles; labels as context)
    one time column + 1-3 numbers of one unit, 2+ rows          line         (x = time)
    one category + one number, at most 30 rows                  bar
    one category + 2-3 numbers of one unit, at most 30 rows     grouped_bar
    anything else (e.g. the MLR report's mixed units)           table
A column is time when its values are dates (2025-06, 2025-06-01) or it is named like a time unit
(month, service_month, year) and holds whole numbers; avg_days_to_close or member_months are numbers.
Numbers of different units (rate, money, count) never share an axis.
"""
from __future__ import annotations

import math
import re

TIME_NAME = re.compile(r"(^|_)(month|date|period|quarter|week|year|day)$", re.I)
DATE_LIKE = re.compile(r"^\d{4}-(\d{2}(-\d{2})?([ T].*)?|Q[1-4])$")
RATE_WORDS = ("rate", "share", "ratio", "pct", "percent")
MONEY_WORDS = ("usd", "amount", "paid", "premium", "cost", "price", "revenue", "commission", "fee", "reserve",
               "pmpm", "dollar")
MAX_BAR_ROWS = 30
_NUMBER_TOKEN = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and not (
        isinstance(value, float) and math.isnan(value))


def _is_time(name: str, values: list) -> bool:
    if values and all(isinstance(v, str) and DATE_LIKE.match(v) for v in values):
        return True
    return bool(TIME_NAME.search(name)) and bool(values) and all(
        isinstance(v, int) and not isinstance(v, bool) for v in values)


def unit(column: str, values: list) -> str:
    """rate | money | number: numbers of different units never share an axis."""
    name = column.lower()
    if any(word in name for word in RATE_WORDS) and all(-1 <= v <= 1 for v in values if is_number(v)):
        return "rate"
    return "money" if any(word in name for word in MONEY_WORDS) else "number"


def column_kinds(columns: list[str], rows: list[list]) -> dict[str, str]:
    """number | time | category per column."""
    kinds = {}
    for i, name in enumerate(columns):
        values = [row[i] for row in rows if i < len(row) and row[i] is not None]
        if len(columns) > 1 and _is_time(name, values):
            kinds[name] = "time"
        elif values and all(is_number(v) for v in values):
            kinds[name] = "number"
        else:
            kinds[name] = "category"
    return kinds


def label(column: str) -> str:
    return column.replace("_", " ")


MONTH_START = re.compile(r"^(\d{4})-(\d{2})(-01)?$")
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def fmt(column: str, value) -> str:
    """A cell as the summary writes it: rates as %, money as $, counts with separators, months as "Jul 2022"."""
    if not is_number(value):
        month = MONTH_START.match(value) if isinstance(value, str) else None
        if month and 1 <= int(month.group(2)) <= 12:
            return f"{MONTHS[int(month.group(2)) - 1]} {month.group(1)}"
        return str(value)
    name = column.lower()
    if any(word in name for word in RATE_WORDS) and -1 <= value <= 1:
        return f"{value:.1%}"
    if any(word in name for word in MONEY_WORDS):
        return f"${value:,.2f}"
    if isinstance(value, int) or float(value).is_integer():
        return f"{int(value):,}"
    return f"{value:,.2f}" if abs(value) >= 1 else f"{value:.3g}"


def choose_chart(columns: list[str], rows: list[list]) -> dict:
    """The chart spec ({type, x, y, title}) for this result shape."""
    if not rows or not columns:
        return {"type": "none", "x": None, "y": [], "title": None}
    kinds = column_kinds(columns, rows)
    numbers = [c for c in columns if kinds[c] == "number"]
    times = [c for c in columns if kinds[c] == "time"]
    dims = [c for c in columns if kinds[c] == "category"]
    one_unit = len({unit(c, [row[columns.index(c)] for row in rows]) for c in numbers}) == 1
    if len(rows) == 1 and numbers:
        return {"type": "metric", "x": None, "y": numbers[:4], "title": None}
    if len(times) == 1 and 1 <= len(numbers) <= 3 and one_unit and not dims and len(rows) >= 2:
        return {"type": "line", "x": times[0], "y": numbers, "title": f"{label(numbers[0])} over {label(times[0])}"}
    if len(dims) == 1 and len(numbers) == 1 and not times and len(rows) <= MAX_BAR_ROWS:
        return {"type": "bar", "x": dims[0], "y": numbers, "title": f"{label(numbers[0])} by {label(dims[0])}"}
    if len(dims) == 1 and 2 <= len(numbers) <= 3 and one_unit and not times and len(rows) <= MAX_BAR_ROWS:
        return {"type": "grouped_bar", "x": dims[0], "y": numbers, "title": f"{', '.join(map(label, numbers))} by "
                f"{label(dims[0])}"}
    return {"type": "table", "x": None, "y": [], "title": None}


def summarize(columns: list[str], rows: list[list], row_count: int, chart: dict) -> str:
    """A one- or two-sentence summary, every number taken from the result."""
    kind = chart["type"]
    if kind == "none":
        return "The query returned no rows."
    index = {c: i for i, c in enumerate(columns)}
    if kind == "metric":
        context = ", ".join(fmt(c, rows[0][index[c]]) for c in columns if c not in chart["y"])
        values = "; ".join(f"{label(c)}: {fmt(c, rows[0][index[c]])}" for c in chart["y"])
        return (f"{context}: {values}." if context else f"{values[0].upper()}{values[1:]}.")
    if kind in ("bar", "grouped_bar"):
        x, y = chart["x"], chart["y"][0]
        points = [(row[index[x]], row[index[y]]) for row in rows if is_number(row[index[y]])]
        if not points:
            return f"{row_count:,} rows."
        if len(points) == 1:
            return f"{label(y).capitalize()} for {points[0][0]}: {fmt(y, points[0][1])}."
        high, low = max(points, key=lambda p: p[1]), min(points, key=lambda p: p[1])
        across = f", across {len(points):,} {label(x)} values" if len(points) == len(rows) else ""
        return (f"{label(y).capitalize()} is highest for {high[0]} ({fmt(y, high[1])}) and lowest for {low[0]} "
                f"({fmt(y, low[1])}){across}.")
    if kind == "line":
        x, y = chart["x"], chart["y"][0]
        points = sorted(((row[index[x]], row[index[y]]) for row in rows if is_number(row[index[y]])),
                        key=lambda p: str(p[0]))
        first, last = points[0], points[-1]
        periods = f" ({len(points):,} periods)" if len(points) == len(rows) else ""
        return (f"{label(y).capitalize()} went from {fmt(y, first[1])} in {fmt(x, first[0])} to {fmt(y, last[1])} "
                f"in {fmt(x, last[0])}{periods}.")
    return _table_summary(columns, rows, row_count, index)


def _table_summary(columns: list[str], rows: list[list], row_count: int, index: dict) -> str:
    """A table over time (e.g. the MLR report): how its headline measure moved; otherwise the row count."""
    kinds = column_kinds(columns, rows)
    times = [c for c in columns if kinds[c] == "time"]
    numbers = [c for c in columns if kinds[c] == "number"]
    if len(times) != 1 or not numbers or len(rows) < 2:
        return f"{row_count:,} rows."
    rates = [c for c in numbers if unit(c, [row[index[c]] for row in rows]) == "rate"]
    y, x = (rates or numbers)[-1 if rates else 0], times[0]
    points = sorted(((row[index[x]], row[index[y]]) for row in rows if is_number(row[index[y]])),
                    key=lambda p: str(p[0]))
    if len(points) < 2:
        return f"{row_count:,} rows."
    split = _split_dimension(columns, rows, index, kinds, x)
    if split:  # one series per category (e.g. MLR by client type and month): the latest period, not one line
        latest = max(str(row[index[x]]) for row in rows)
        at = [(row[index[split]], row[index[y]], row[index[x]]) for row in rows
              if str(row[index[x]]) == latest and is_number(row[index[y]])]
        if len(at) >= 2:
            (high, high_y, when), (low, low_y, _) = max(at, key=lambda p: p[1]), min(at, key=lambda p: p[1])
            return (f"In {fmt(x, when)}, {label(y)} was highest for {high} ({fmt(y, high_y)}) and lowest for {low} "
                    f"({fmt(y, low_y)}); {row_count:,} rows.")
    (first_x, first_y), (last_x, last_y) = points[0], points[-1]
    return (f"{label(y).capitalize()} went from {fmt(y, first_y)} in {fmt(x, first_x)} to {fmt(y, last_y)} in "
            f"{fmt(x, last_x)}; {row_count:,} rows.")


def _split_dimension(columns: list[str], rows: list[list], index: dict, kinds: dict, time: str) -> str | None:
    """A category that splits a time series into several (one row per period and category), if any."""
    for column in (c for c in columns if kinds[c] == "category"):
        pairs = {(str(row[index[time]]), str(row[index[column]])) for row in rows}
        if len({str(row[index[column]]) for row in rows}) >= 2 and len(pairs) == len(rows):
            return column
    return None


def _tokens(text: str) -> set[str]:
    """Numbers in a text, normalized: '$1,234.50' -> '1234.50', '14.2%' -> '14.2'."""
    return {token.replace(",", "") for token in _NUMBER_TOKEN.findall(text)}


def unsupported_numbers(summary: str, columns: list[str], rows: list[list], row_count: int) -> set[str]:
    """Numbers in the summary that appear nowhere in the result (as formatted) or in its row count.

    Empty set = the summary passes the numbers-in-text check.
    """
    allowed = _tokens(f"{row_count:,} {row_count} {len(rows):,} {len(rows)}")
    for column in columns:  # numbers in column names ("top 5 states") are structure, not data
        allowed |= _tokens(label(column))
    for row in rows:
        for column, value in zip(columns, row):
            allowed |= _tokens(fmt(column, value)) | _tokens(str(value))
    return _tokens(summary) - allowed


def present(columns: list[str], rows: list[list], row_count: int) -> tuple[dict, str]:
    """Chart spec and a checked summary; falls back to the row count if a number cannot be traced."""
    chart = choose_chart(columns, rows)
    summary = summarize(columns, rows, row_count, chart)
    if unsupported_numbers(summary, columns, rows, row_count):
        summary = f"{row_count:,} rows."
    return chart, summary
