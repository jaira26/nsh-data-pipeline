"""Altair charts for an answer, drawn from the API's chart spec (the API picks the type; this draws it).

Rules (dataviz method): one value axis (the API never mixes units), categorical colours in a fixed order
(blue, orange, green: colour-blind checked on the paper background), thin marks with rounded data ends and
a gap between bars, 2px lines with ringed markers, a recessive grid, a legend only for 2+ series, the
leading bar labelled directly, and a hover tooltip on every mark (a crosshair on lines).
"""
from __future__ import annotations

import altair as alt
import pandas as pd

from nsh_pipeline.api.presentation import DATE_LIKE, is_number, label, unit

SERIES = ["#2a78d6", "#eb6834", "#1f9d74"]
INK, INK_2, GRID, SURFACE = "#1b1d22", "#5b5d63", "#e8e3d8", "#fbf9f4"
FONT = "Public Sans"
AXIS_FORMAT = {"rate": ".0%", "money": "$,.0f", "number": ",.0f"}
TOOLTIP_FORMAT = {"rate": ".1%", "money": "$,.2f", "number": ",.2f"}


def frame(columns: list[str], rows: list[list]) -> pd.DataFrame:
    return pd.DataFrame([list(r) for r in rows], columns=columns)


def _unit(df: pd.DataFrame, column: str) -> str:
    return unit(column, [v for v in df[column].tolist() if is_number(v)])


def _formats(df: pd.DataFrame, column: str) -> tuple[str, str]:
    kind = _unit(df, column)
    values = [v for v in df[column].tolist() if is_number(v)]
    axis = AXIS_FORMAT[kind] if kind != "number" or all(float(v).is_integer() for v in values) else ",.2f"
    tooltip = TOOLTIP_FORMAT[kind] if kind != "number" or not all(float(v).is_integer() for v in values) else ",.0f"
    return axis, tooltip


def _style(chart: alt.Chart) -> alt.Chart:
    return (chart.configure(background=SURFACE, font=FONT)
            .configure_view(stroke=None)
            .configure_axis(labelColor=INK_2, titleColor=INK_2, gridColor=GRID, domain=False, ticks=False,
                            labelFontSize=12, titleFontSize=12, titleFontWeight=500, labelPadding=6)
            .configure_legend(orient="top", labelColor=INK_2, title=None, labelFontSize=12, symbolType="circle"))


def bar_chart(df: pd.DataFrame, x: str, y: str) -> alt.Chart:
    axis_format, tooltip_format = _formats(df, y)
    order = df.sort_values(y, ascending=False)[x].astype(str).tolist()  # ranked; layering drops "-x" sorts
    top = float(pd.to_numeric(df[y], errors="coerce").max() or 0)
    base = alt.Chart(df).encode(
        y=alt.Y(f"{x}:N", sort=order, title=None, axis=alt.Axis(labelLimit=240, labelColor=INK)),
        x=alt.X(f"{y}:Q", title=label(y), axis=alt.Axis(format=axis_format, tickCount=5),
                scale=alt.Scale(domain=[0, top * 1.12 if top > 0 else 1])),  # room for the leader's label
        tooltip=[alt.Tooltip(f"{x}:N", title=label(x)), alt.Tooltip(f"{y}:Q", title=label(y), format=tooltip_format)])
    bars = base.mark_bar(color=SERIES[0], cornerRadiusEnd=4, height={"band": 0.72})
    leader = base.transform_window(rank="rank()", sort=[alt.SortField(y, order="descending")]) \
        .transform_filter("datum.rank == 1") \
        .mark_text(align="left", dx=6, color=INK, fontWeight=600) \
        .encode(text=alt.Text(f"{y}:Q", format=tooltip_format))
    return _style((bars + leader).properties(height=max(140, 36 * len(df) + 30)))


def grouped_bar_chart(df: pd.DataFrame, x: str, ys: list[str]) -> alt.Chart:
    axis_format, tooltip_format = _formats(df, ys[0])
    long = df.melt(id_vars=[x], value_vars=ys, var_name="series", value_name="value")
    long["series"] = long["series"].map(label)
    order = [label(y) for y in ys]
    ranked = df.sort_values(ys[0], ascending=False)[x].astype(str).tolist()
    chart = alt.Chart(long).mark_bar(cornerRadiusEnd=4, height={"band": 0.8}).encode(
        y=alt.Y(f"{x}:N", sort=ranked, title=None, axis=alt.Axis(labelLimit=240, labelColor=INK)),
        yOffset=alt.YOffset("series:N", sort=order),
        x=alt.X("value:Q", title=None, axis=alt.Axis(format=axis_format, tickCount=5)),
        color=alt.Color("series:N", sort=order, scale=alt.Scale(domain=order, range=SERIES[: len(ys)])),
        tooltip=[alt.Tooltip(f"{x}:N", title=label(x)), alt.Tooltip("series:N", title="Measure"),
                 alt.Tooltip("value:Q", title="Value", format=tooltip_format)])
    return _style(chart.properties(height=max(140, 26 * len(df) * len(ys) + 40)))


def line_chart(df: pd.DataFrame, x: str, ys: list[str]) -> alt.Chart:
    axis_format, tooltip_format = _formats(df, ys[0])
    temporal = all(isinstance(v, str) and DATE_LIKE.match(v) and "Q" not in v for v in df[x].dropna())
    data = df.copy()
    if temporal:
        data[x] = pd.to_datetime(data[x], errors="coerce")
    long = data.melt(id_vars=[x], value_vars=ys, var_name="series", value_name="value")
    long["series"] = long["series"].map(label)
    order = [label(y) for y in ys]
    x_type = "T" if temporal else ("Q" if pd.api.types.is_numeric_dtype(long[x]) else "O")
    x_enc = alt.X(f"{x}:{x_type}", title=None, axis=alt.Axis(format="%b %Y", labelAngle=0, tickCount=6)
                  if temporal else alt.Axis(labelAngle=0))
    color = alt.Color("series:N", sort=order, scale=alt.Scale(domain=order, range=SERIES[: len(ys)]),
                      legend=alt.Legend() if len(ys) > 1 else None)
    base = alt.Chart(long).encode(x=x_enc, y=alt.Y("value:Q", title=None if len(ys) > 1 else label(ys[0]),
                                                   axis=alt.Axis(format=axis_format, tickCount=5)), color=color)
    nearest = alt.selection_point(nearest=True, on="pointerover", fields=[x], empty=False)
    lines = base.mark_line(strokeWidth=2, interpolate="monotone")
    points = base.mark_point(filled=True, size=64, stroke=SURFACE, strokeWidth=2, opacity=1)
    tooltip = [alt.Tooltip(f"{x}:{x_type}", title=label(x), format="%b %Y" if temporal else None),
               alt.Tooltip("series:N", title="Measure"), alt.Tooltip("value:Q", title="Value", format=tooltip_format)]
    rule = alt.Chart(long).mark_rule(color=INK_2, strokeDash=[3, 3]).encode(
        x=f"{x}:{x_type}", opacity=alt.condition(nearest, alt.value(0.6), alt.value(0)), tooltip=tooltip
    ).add_params(nearest)
    return _style(alt.layer(lines, points.encode(tooltip=tooltip), rule).properties(height=300))


def build_chart(spec: dict, columns: list[str], rows: list[list]) -> alt.Chart | None:
    """The Altair chart for a bar, grouped bar or line spec; None for metric, table and none."""
    kind = (spec or {}).get("type")
    if kind not in ("bar", "grouped_bar", "line") or not rows:
        return None
    df = frame(columns, rows)
    if kind == "bar":
        return bar_chart(df, spec["x"], spec["y"][0])
    if kind == "grouped_bar":
        return grouped_bar_chart(df, spec["x"], spec["y"])
    return line_chart(df, spec["x"], spec["y"])


def probability_histogram(probabilities: list[float], threshold: float) -> alt.Chart:
    """Distribution of denial probabilities with the decision threshold marked (risk page, batch scoring)."""
    df = pd.DataFrame({"denial_probability": probabilities})
    bars = alt.Chart(df).mark_bar(color=SERIES[0], cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("denial_probability:Q", bin=alt.Bin(maxbins=20, extent=[0, 1]), title="Denial probability",
                axis=alt.Axis(format=".0%")),
        y=alt.Y("count():Q", title="Swipes"), tooltip=[alt.Tooltip("count():Q", title="Swipes")])
    line = alt.Chart(pd.DataFrame({"threshold": [threshold]})).mark_rule(color=INK, strokeDash=[4, 3]).encode(
        x="threshold:Q", tooltip=[alt.Tooltip("threshold:Q", title="Decision threshold", format=".2f")])
    return _style((bars + line).properties(height=220))
