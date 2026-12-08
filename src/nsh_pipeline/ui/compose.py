"""How an answer becomes a report: the concept's widget layout, chosen from the shape of the result.

The NSH design concept composes each report from a widget kit (KPI tiles, ranked bars, diverging bars, donut,
trend line, scatter, detail grid). Here the layout follows the API's chart spec and the columns' kinds and units
(api/presentation.py), so the same result always gets the same layout and every number shown is one of the
returned values or a plain aggregate of them (highest, lowest, total, unweighted mean, change between periods).

    category + rate            KPIs · ranked bars with the mean dashed | diverging bars around the mean · grid
    category + count / money   KPIs · donut of shares | ranked bars · grid
    category + 2-3 measures    KPIs · split bars | scatter of the first two · grid
    month + 1 measure          KPIs (latest, change) · trend | months around the mean · grid
    month + several measures   KPIs · trend of the headline rate | trend of a money pair (e.g. PMPM) · grid
    one row                    KPI tiles
"""
from __future__ import annotations

import re
from html import escape

from nsh_pipeline.api.presentation import MONTH_START, MONTHS, column_kinds, fmt, is_number, unit
from nsh_pipeline.ui import widgets as w

DONUT_MAX = 6
CHART_MAX_ROWS = 30
LOWER_IS_BETTER = ("denial", "denied", "loss_ratio", "mlr", "claims_pmpm", "days", "aging", "aged", "open_",
                   "overdue", "late", "escalat", "decline")
HIGHER_IS_BETTER = ("approv", "resolved", "collected", "retention")
NOT_ADDITIVE = ("avg", "mean", "median", "pmpm", "per_", "rate", "ratio", "share", "pct", "percent", "days", "age",
                "size", "score")
_NUMBER = re.compile(r"(?<![\w.])(\$?-?\d(?:[\d,]*\d)?(?:\.\d+)?%?)")  # no trailing comma
_MONTH_YEAR = re.compile(r"\b(" + "|".join(MONTHS) + r") <b>(\d{4})</b>")
WORDS = {"usd": "($)", "pmpm": "PMPM", "mlr": "MLR", "sla": "SLA", "pct": "(%)", "id": "ID", "ytd": "YTD"}


def label(column: str) -> str:
    """A column as a display label: "claims_paid_usd" -> "claims paid ($)", "premium_pmpm" -> "premium PMPM"."""
    return " ".join(WORDS.get(word, word) for word in column.lower().split("_") if word)


def cap(text: str) -> str:
    """First letter up, the rest as is (str.capitalize would turn "PMPM" into "pmpm")."""
    return text[:1].upper() + text[1:]


def polarity(column: str) -> int:
    """-1 lower is better, +1 higher is better, 0 unknown (neutral colours, no "favorable" wording)."""
    name = column.lower()
    if any(word in name for word in LOWER_IS_BETTER):
        return -1
    return 1 if any(word in name for word in HIGHER_IS_BETTER) else 0


def additive(column: str, kind: str) -> bool:
    """Counts and money totals can be summed and shown as shares; rates, averages and PMPMs cannot."""
    return kind in ("money", "number") and not any(word in column.lower() for word in NOT_ADDITIVE)


def compact(value: float, kind: str) -> str:
    """Axis labels: 12%, $1.2M, 3.4k."""
    if kind == "rate":
        return f"{value:.0%}" if abs(value) >= 0.1 else f"{value:.1%}"
    prefix, size = ("$" if kind == "money" else ""), abs(value)
    for limit, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if size >= limit:
            return f"{'-' if value < 0 else ''}{prefix}{size / limit:.1f}{suffix}"
    return f"{'-' if value < 0 else ''}{prefix}{size:,.0f}" if size >= 10 else f"{value:.2g}"


def month_label(value, same_year: bool) -> str:
    match = MONTH_START.match(value) if isinstance(value, str) else None
    if match and 1 <= int(match.group(2)) <= 12:
        name = MONTHS[int(match.group(2)) - 1]
        return name if same_year else f"{name} {match.group(1)[2:]}"
    return str(value)


def title_of(answer: dict, name: str | None = None) -> str:
    """The report's title: the saved or template name, else the chart title, else the question."""
    if name:
        return name
    title = (answer.get("chart") or {}).get("title")
    return (title[:1].upper() + title[1:]) if title else answer.get("question", "Report")


def narrative(summary: str | None) -> str:
    """The API's numbers-only summary with its figures in bold (the concept's narrative paragraph)."""
    if not summary:
        return ""
    bold = _NUMBER.sub(lambda m: f"<b>{m.group(1)}</b>", escape(summary))
    return _MONTH_YEAR.sub(r"\1 \2", bold)  # "Jan 2025" is a date, not a figure


def _diverging_style(column: str) -> tuple[tuple[str, str], tuple[str, str], str]:
    p = polarity(column)
    if p < 0:
        return ("below mean (favorable)", "var(--div-cool)"), ("above mean (hot)", "var(--div-hot)"), \
            "blue = favorable (below), red = hot (above)"
    if p > 0:
        return ("below mean (watch)", "var(--div-hot)"), ("above mean (favorable)", "var(--div-cool)"), \
            "blue = favorable (above), red = watch (below)"
    return ("below mean", "var(--s1)"), ("above mean", "var(--s3)"), "left = below, right = above"


def _change(column: str, kind: str, previous, current, period: str) -> tuple[str, str]:
    """'▲ 0.4 pt vs May 2025' and the delta class (up = good, down = bad, flat = unknown or none)."""
    if not (is_number(previous) and is_number(current)):
        return "—", "flat"
    diff = current - previous
    if diff == 0:
        return f"— no change vs {period}", "flat"
    arrow = "▲" if diff > 0 else "▼"
    if kind == "rate":
        text = f"{arrow} {abs(diff) * 100:.1f} pt vs {period}"
    elif previous:
        text = f"{arrow} {abs(diff / previous):.1%} vs {period}"
    else:
        text = f"{arrow} {fmt(column, abs(diff))} vs {period}"
    p = polarity(column)
    return text, ("flat" if p == 0 else "up" if (diff > 0) == (p > 0) else "down")


LAYOUTS = ("auto", "table")  # the display switch: the composed layout, or the table alone (no LLM involved)


def compose(answer: dict, rank: str = "value", layout: str = "auto") -> dict:
    """{kpis, rows, blocks, grid}: HTML for the report body and the names of the widgets used.
    layout "table" shows the result as the sortable table only."""
    columns, rows = list(answer.get("columns") or []), [list(r) for r in answer.get("rows") or []]
    empty = {"kpis": "", "rows": [], "blocks": [], "grid": ""}
    if answer.get("status") != "ok" or not rows or not columns:
        return empty
    kinds = column_kinds(columns, rows)
    col = {c: [r[i] if i < len(r) else None for r in rows] for i, c in enumerate(columns)}
    nums = [c for c in columns if kinds[c] == "number"]
    units = {c: unit(c, col[c]) for c in nums}
    cats = [c for c in columns if kinds[c] == "category"]
    times = [c for c in columns if kinds[c] == "time"]
    chart = answer.get("chart") or {}
    out = {**empty, "grid": _grid(columns, rows, kinds, answer)}
    if layout == "table":
        return {**out, "blocks": ["grid"]}
    if not nums:
        return out
    if len(rows) == 1:
        tiles = [(cap(label(c)), fmt(c, col[c][0]), _context(columns, rows[0], kinds), "flat")
                 for c in nums[:4]]
        out.update(kpis=w.kpis(tiles), blocks=["kpi tiles"])
        if len(nums) <= 4:
            out["grid"] = ""
        return out
    if times:
        split = _split_column(times[0], cats, col, len(rows))
        if split:
            return _split_time_report(out, times[0], split, nums, units, col)
        return _time_report(out, times[0], nums, units, col, chart, rows, columns)
    if cats:
        return _category_report(out, cats[0], nums, units, col, chart, rows, columns, rank)
    out.update(kpis=w.kpis([("Rows", f"{len(rows):,}", "in this result", "flat")]))
    return out


def _context(columns, row, kinds) -> str:
    parts = [fmt(c, row[i]) for i, c in enumerate(columns) if kinds[c] != "number" and row[i] is not None]
    return " · ".join(parts) or "—"


def _grid(columns, rows, kinds, answer) -> str:
    """Every row the API returned, sortable by any column (the API caps the rows it sends at api.max_rows)."""
    body = [[fmt(c, r[i]) if r[i] is not None else "—" for i, c in enumerate(columns)] for r in rows]
    raw = [[r[i] if kinds[c] in ("number", "time") else None for i, c in enumerate(columns)] for r in rows]
    total = int(answer.get("row_count") or len(rows))
    count = (f"first {len(rows):,} of {total:,} rows (the API's row cap)" if total > len(rows)
             else f"{total:,} row{'s' * (total != 1)}")
    note = count + (" · click a column to sort" if len(rows) > 1 else "")
    return w.grid([label(c) for c in columns], body, note=note, numeric=[kinds[c] == "number" for c in columns],
                  raw=raw)


def _category_report(out, x, nums, units, col, chart, rows, columns, rank) -> dict:
    ys = [c for c in (chart.get("y") or []) if c in nums] or nums
    m = next((c for c in ys if units[c] == "rate"), ys[0])
    kind, n = units[m], len(rows)
    names = [str(v) for v in col[x]]
    values = col[m]
    pairs = [(names[i], values[i]) for i in range(n) if is_number(values[i])]
    if not pairs:
        return out
    hi, lo = max(pairs, key=lambda p: p[1]), min(pairs, key=lambda p: p[1])
    tiles = [(f"Highest {label(m)}", fmt(m, hi[1]), hi[0], "flat"),
             (f"Lowest {label(m)}", fmt(m, lo[1]), lo[0], "flat")]
    mean = sum(v for _, v in pairs) / len(pairs)
    if additive(m, kind) and all(v >= 0 for _, v in pairs):
        tiles.append((f"Total {label(m)}", fmt(m, sum(v for _, v in pairs)), f"across {len(pairs)} {label(x)}s",
                      "flat"))
    else:
        tiles.append((f"Mean {label(m)}", fmt(m, mean), f"unweighted, across {len(pairs)}", "flat"))
    tiles.append((f"{cap(label(x))} values", f"{n:,}", "in this result", "flat"))
    out["kpis"] = w.kpis(tiles)
    if n > CHART_MAX_ROWS:
        out["blocks"] = ["kpi tiles", "grid"]
        return out

    order = list(range(n))
    if rank == "alpha":
        order.sort(key=lambda i: names[i].lower())
    else:
        order.sort(key=lambda i: (values[i] is None, -(values[i] or 0)))
    ranked = [(names[i], values[i], fmt(m, values[i])) for i in order if is_number(values[i])]
    top = max(max(v for _, v, _ in ranked), 0) * 1.0 or 1.0
    title = f"{cap(label(m))} by {label(x)}"
    blocks: list[tuple[float, str]] = []
    others = [c for c in ys if c != m]
    same_unit = [c for c in others if units[c] == kind][:2]
    if chart.get("type") == "grouped_bar" and same_unit:
        series = [m] + same_unit
        rows_ = [(names[i], [col[c][i] for c in series], [fmt(c, col[c][i]) for c in series]) for i in order]
        top_all = max((col[c][i] or 0) for c in series for i in range(n)) or 1.0
        blocks.append((1.3, w.chart_box(w.split_bars(rows_, top_all, [label(c) for c in series], title=title,
                                                     sub=" vs ".join(label(c) for c in series)))))
        names_used = ["split bar"]
        if n >= 4:
            blocks.append((1.0, w.chart_box(_scatter(series[0], series[1], x, col, units, n))))
            names_used.append("scatter")
    elif kind == "rate" or any(v < 0 for _, v, _ in ranked) or not additive(m, kind):
        blocks.append((1.25, w.chart_box(w.hbars(ranked, top * 1.0, title=title, sub=f"dashed = unweighted mean "
                                                 f"{fmt(m, mean)}", ref=mean, ref_label=f"mean {fmt(m, mean)}"))))
        below, above, legend_text = _diverging_style(m)
        div = w.dbars(ranked, mean, f"mean {fmt(m, mean)}", title=f"{cap(label(m))} vs mean",
                      sub=f"deviation from {fmt(m, mean)} · {legend_text}", below=below, above=above)
        blocks.append((1.0, w.chart_box(div)))
        names_used = ["ranked bar", "diverging bar"]
        if others and n >= 4 and len(blocks) == 2:
            out_extra = _scatter(m, others[0], x, col, units, n)
            out["rows"].append(w.rowgrid([(1.0, w.chart_box(out_extra))]))
            names_used.append("scatter")
    else:
        if n <= 12:
            share = sorted(ranked, key=lambda r: -r[1])
            slices = share[:DONUT_MAX - 1] + ([("Other", sum(v for _, v, _ in share[DONUT_MAX - 1:]), "")]
                                              if len(share) > DONUT_MAX else share[DONUT_MAX - 1:DONUT_MAX])
            slices = [(name, v, shown or fmt(m, v)) for name, v, shown in slices]
            total = sum(v for _, v, _ in share)
            blocks.append((1.25, w.chart_box(w.donut(slices, title=f"Share of {label(m)} by {label(x)}",
                                                    sub=f"{len(share)} {label(x)}s · shaded by volume",
                                                    total_text=compact(total, kind)))))
            names_used = ["donut"]
        else:
            names_used = []
        blocks.append((1.25, w.chart_box(w.hbars(ranked, top, title=title, sub="ranked by value"
                                                if rank != "alpha" else "alphabetical"))))
        names_used.append("ranked bar")
    out["rows"].insert(0, w.rowgrid(blocks))
    out["blocks"] = ["kpi tiles"] + names_used + ["grid"]
    return out


def _scatter(a, b, x, col, units, n) -> str:
    points = [(str(col[x][i]), col[a][i], col[b][i],
               f"{col[x][i]}: {label(a)} {fmt(a, col[a][i])}, {label(b)} {fmt(b, col[b][i])}") for i in range(n)
              if is_number(col[a][i]) and is_number(col[b][i])]
    same = units[a] == units[b]
    return w.scatter(points, title=f"{cap(label(b))} vs {label(a)}",
                     sub="each point is one " + label(x) + (" · dashed = equal values" if same else ""),
                     xlab=label(a), ylab=label(b), ref_line=same, axis_text=lambda v: compact(v, units[a]))


def _split_column(t: str, cats: list[str], col: dict, n: int) -> str | None:
    """The category that splits a trend into lines: a date and a category with 2 to 3 values (one colour each),
    one row per date and category, e.g. MLR by client type and month."""
    for x in cats:
        groups = {str(v) for v in col[x]}
        pairs = {(str(col[t][i]), str(col[x][i])) for i in range(n)}
        if 2 <= len(groups) <= len(w.SERIES) and len(pairs) == n:
            return x
    return None


def _split_time_report(out, t, x, nums, units, col) -> dict:
    """One line per category over time, with the latest value of each as a tile."""
    m = next((c for c in nums if units[c] == "rate"), nums[0])
    n = len(col[t])
    raw = {str(v): v for v in col[t]}
    periods = sorted(raw)
    groups = list(dict.fromkeys(str(v) for v in col[x]))
    value = {(str(col[t][i]), str(col[x][i])): col[m][i] for i in range(n)}
    years = {p[:4] for p in periods}
    labels = [month_label(raw[p], len(years) == 1) for p in periods]
    full = [fmt(t, raw[p]) for p in periods]
    series, tiles = [], []
    for g in groups:
        vals = [value.get((p, g)) if is_number(value.get((p, g))) else None for p in periods]
        series.append((g, vals, [fmt(m, v) if v is not None else "—" for v in vals]))
        known = [(i, v) for i, v in enumerate(vals) if v is not None]
        if known:
            i, last = known[-1]
            if len(known) > 1:
                delta, cls = _change(m, units[m], known[-2][1], last, full[known[-2][0]])
            else:
                delta, cls = full[i], "flat"
            tiles.append((f"{g} · {label(m)}", fmt(m, last), delta, cls))
    out["kpis"] = w.kpis(tiles)
    kind = units[m]
    chart = w.line(labels, series, title=f"{cap(label(m))} by {label(x)}",
                   sub=f"one line per {label(x)} · {full[0]} – {full[-1]}", axis_text=lambda v: compact(v, kind))
    out["rows"].insert(0, w.rowgrid([(1.0, w.chart_box(chart))]))
    out["blocks"] = ["kpi tiles", f"trend line (by {label(x)})", "grid"]
    return out


def _time_report(out, t, nums, units, col, chart, rows, columns) -> dict:
    order = sorted(range(len(rows)), key=lambda i: str(col[t][i]))
    periods = [col[t][i] for i in order]
    years = {str(p)[:4] for p in periods}
    labels = [month_label(p, len(years) == 1) for p in periods]
    full = [fmt(t, p) for p in periods]

    def series_of(c):
        vals = [col[c][i] for i in order]
        return label(c), [v if is_number(v) else None for v in vals], [fmt(c, v) for v in vals]

    ranked_measures = sorted(nums, key=lambda c: (units[c] != "rate", nums.index(c)))
    tiles = []
    for c in ranked_measures[:4]:
        vals = [col[c][i] for i in order]
        last = vals[-1]
        delta, cls = _change(c, units[c], vals[-2] if len(vals) > 1 else None, last, full[-2] if len(full) > 1
                             else "")
        tiles.append((cap(label(c)), fmt(c, last), delta if len(vals) > 1 else full[-1], cls))
    out["kpis"] = w.kpis(tiles)
    ys = [c for c in (chart.get("y") or []) if c in nums]
    blocks: list[tuple[float, str]] = []
    if chart.get("type") == "line" and ys:
        kind = units[ys[0]]
        sub = f"{label(ys[0])}, {full[0]} – {full[-1]}" if len(ys) == 1 else f"{full[0]} – {full[-1]}"
        trend = w.line(labels, [series_of(c) for c in ys], title=f"{cap(label(ys[0]))} trend"
                       if len(ys) == 1 else "Trend", sub=sub, axis_text=lambda v: compact(v, kind))
        if len(ys) == 1 and 3 <= len(periods) <= 24:
            m = ys[0]
            vals = [col[m][i] for i in order]
            mean = sum(v for v in vals if is_number(v)) / max(1, sum(1 for v in vals if is_number(v)))
            below, above, legend_text = _diverging_style(m)
            div = w.dbars([(full[i], vals[i], fmt(m, vals[i])) for i in range(len(vals)) if is_number(vals[i])],
                          mean, f"mean {fmt(m, mean)}", title=f"Each {label(t)} vs the mean",
                          sub=f"deviation from {fmt(m, mean)} · {legend_text}", below=below, above=above)
            blocks = [(1.2, w.chart_box(trend)), (1.0, w.chart_box(div))]
            names_used = ["trend line", "diverging bar"]
        else:
            blocks = [(1.0, w.chart_box(trend))]
            names_used = ["trend line"]
    else:
        rates = [c for c in nums if units[c] == "rate"]
        money = [c for c in nums if units[c] == "money"]
        headline = rates[0] if rates else nums[0]
        kind = units[headline]
        blocks.append((1.2, w.chart_box(w.line(labels, [series_of(headline)],
                                               title=f"{cap(label(headline))} trend",
                                               sub=f"{full[0]} – {full[-1]}",
                                               axis_text=lambda v: compact(v, kind)))))
        names_used = ["trend line"]
        pmpm = [c for c in money if "pmpm" in c.lower()]
        totals = [c for c in money if c not in pmpm]
        pair = pmpm if len(pmpm) >= 2 else totals if len(totals) >= 2 else []
        if pair:
            blocks.append((1.0, w.chart_box(w.line(labels, [series_of(c) for c in pair[:3]],
                                                   title=cap(" vs ".join(label(c) for c in pair[:3])),
                                                   sub="same axis, dollars", axis_text=lambda v: compact(v, "money")))))
            names_used.append("trend line (pair)")
    out["rows"].insert(0, w.rowgrid(blocks))
    out["blocks"] = ["kpi tiles"] + names_used + ["grid"]
    return out
