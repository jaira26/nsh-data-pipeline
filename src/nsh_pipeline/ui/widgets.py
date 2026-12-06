"""The report widgets of the NSH design concept, as HTML/SVG strings (rendered with st.html).

Ported from the concept's widget kit (02-design-concept.html): KPI tiles, ranked / threshold bars with a dashed
reference line, split bars (two or three series), diverging bars around a mean, a donut, a trend line with an
area, a scatter, and the detail grid. Colours are the concept's CSS variables (theme.py), so every widget follows
the light and dark themes; marks carry <title> tooltips like the concept. Values arrive already formatted:
these functions only draw.
"""
from __future__ import annotations

from html import escape

SEQ_RAMP = ("#184f95", "#256abf", "#2a78d6", "#3987e5", "#6da7ec", "#9ec5f4")   # concept "seq" donut ramp
SERIES = ("var(--s1)", "var(--s3)", "var(--serious)")


def _e(text) -> str:
    return escape(str(text), quote=True)


def _value_column(shown: list[str]) -> str:
    """The bars' value column sized to the longest value ("17.3%" fits 54px, "$312,275.29" needs ~83px)."""
    longest = max((len(text) for text in shown), default=0)
    return f"--vv:{max(54, longest * 7 + 6)}px"


TRACK = "(100% - 166px - var(--vv,54px))"   # the bar track: row width less name (150), value and two 8px gaps


def head(title: str, sub: str | None = None) -> str:
    return f'<div class="ct">{_e(title)}</div>' + (f'<div class="cs">{_e(sub)}</div>' if sub else "")


def chart_box(inner: str) -> str:
    return f'<div class="chart">{inner}</div>'


def legend(items: list[tuple[str, str]]) -> str:
    spans = "".join(f'<span><span class="sw" style="background:{color}"></span>{_e(name)}</span>'
                    for name, color in items)
    return f'<div class="legend">{spans}</div>'


def kpis(items: list[tuple[str, str, str, str]]) -> str:
    """[(label, value, delta text, delta class up|down|flat)] as the concept's KPI row."""
    tiles = "".join(f'<div class="kpi"><div class="lab">{_e(lab)}</div><div class="val tnum">{_e(val)}</div>'
                    f'<div class="delta {_e(cls)}">{_e(delta)}</div></div>' for lab, val, delta, cls in items)
    n = max(1, min(4, len(items)))
    return f'<div class="kpis" style="grid-template-columns:repeat({n},1fr)">{tiles}</div>'


def hbars(rows: list[tuple[str, float, str]], top: float, *, title: str, sub: str | None = None,
          ref: float | None = None, ref_label: str | None = None, colors: list[str] | None = None,
          legend_items: list[tuple[str, str]] | None = None) -> str:
    """Ranked (or threshold) bars: rows of (name, value, formatted value); a dashed line at ``ref``."""
    top = top or 1.0
    html = head(title, sub) + f'<div class="hbars" style="{_value_column([r[2] for r in rows])}">'
    if ref is not None:
        left = f"calc(158px + {TRACK}*{max(0.0, min(1.0, ref / top)):.3f})"
        html += (f'<div class="avgline" style="left:{left}"></div>'
                 f'<div class="avgtag" style="left:{left}">{_e(ref_label or "")}</div>')
    for i, (name, value, shown) in enumerate(rows):
        width = max(0.0, min(100.0, value / top * 100)) if value is not None else 0.0
        color = (colors[i] if colors else "var(--s1)")
        html += (f'<div class="hbar"><span class="nm" title="{_e(name)}">{_e(name)}</span><span class="track">'
                 f'<span class="fill" style="width:{width:.1f}%;background:{color}" title="{_e(name)}: {_e(shown)}">'
                 f'</span></span><span class="vv">{_e(shown)}</span></div>')
    html += "</div>"
    return html + (legend(legend_items) if legend_items else "")


def split_bars(rows: list[tuple[str, list[float], list[str]]], top: float, series: list[str], *, title: str,
               sub: str | None = None) -> str:
    """Two or three series per row (the concept's VIP / non-VIP split)."""
    top = top or 1.0
    html = head(title, sub) + f'<div class="hbars" style="{_value_column([r[2][0] for r in rows])}">'
    for name, values, shown in rows:
        fills = "".join(
            f'<span class="fill" style="width:{max(0.0, min(100.0, (v or 0) / top * 100)):.1f}%;'
            f'background:{SERIES[j % len(SERIES)]}" title="{_e(series[j])}: {_e(shown[j])}"></span>'
            for j, v in enumerate(values))
        html += (f'<div class="hbar split"><span class="nm" title="{_e(name)}">{_e(name)}</span>'
                 f'<span class="track">{fills}</span><span class="vv">{_e(shown[0])}</span></div>')
    html += "</div>"
    return html + legend([(s, SERIES[j % len(SERIES)]) for j, s in enumerate(series)])


def dbars(rows: list[tuple[str, float, str]], mid: float, mid_label: str, *, title: str, sub: str | None = None,
          below: tuple[str, str] = ("below mean", "var(--div-cool)"),
          above: tuple[str, str] = ("above mean", "var(--div-hot)")) -> str:
    """Diverging bars around ``mid``: left of the dashed line below it, right above it."""
    spread = max((abs(v - mid) for _, v, _ in rows if v is not None), default=0.0) or 1.0
    # the mean's tag sits above the first row, where the dashed midline starts (as in the concept's ranked bars)
    html = (head(title, sub) + f'<div class="dbars" style="{_value_column([r[2] for r in rows])}">'
            '<div style="position:relative;height:0">'
            f'<span class="dmidtag">{_e(mid_label)}</span></div>')
    for name, value, shown in rows:
        delta = (value or 0.0) - mid
        half = min(50.0, abs(delta) / spread * 50)
        side = (f"left:50%;width:{half:.1f}%;background:{above[1]}" if delta >= 0
                else f"right:50%;width:{half:.1f}%;background:{below[1]}")
        html += (f'<div class="dbar"><span class="nm" title="{_e(name)}">{_e(name)}</span><span class="dtrack">'
                 f'<span class="dmid"></span><span class="dfill" style="{side}" title="{_e(name)}: {_e(shown)}">'
                 f'</span></span><span class="vv">{_e(shown)}</span></div>')
    return html + "</div>" + legend([below, above])


def donut(slices: list[tuple[str, float, str]], *, title: str, sub: str | None = None, total_text: str = "",
          colors: list[str] | None = None) -> str:
    """A donut of shares: slices of (name, value, formatted value); the total in the middle."""
    import math

    total = sum(max(0.0, v) for _, v, _ in slices) or 1.0
    colors = colors or [SEQ_RAMP[min(i, len(SEQ_RAMP) - 1)] for i in range(len(slices))]
    cx = cy = 80
    r, angle, wedges, rows = 64, 0.0, "", ""
    for i, (name, value, shown) in enumerate(slices):
        share = max(0.0, value) / total
        a1 = angle + share * 2 * math.pi
        x0, y0 = cx + r * math.sin(angle), cy - r * math.cos(angle)
        x1, y1 = cx + r * math.sin(a1), cy - r * math.cos(a1)
        large = 1 if (a1 - angle) > math.pi else 0
        if share >= 0.9999:  # a full circle cannot be drawn as one arc
            wedges += (f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{colors[i]}">'
                       f'<title>{_e(name)}: {_e(shown)}</title></circle>')
        else:
            wedges += (f'<path d="M{cx},{cy} L{x0:.1f},{y0:.1f} A{r},{r} 0 {large} 1 {x1:.1f},{y1:.1f} Z" '
                       f'fill="{colors[i]}" stroke="var(--surface)" stroke-width="2"><title>{_e(name)}: {_e(shown)} '
                       f'({share:.0%})</title></path>')
        rows += (f'<div class="dl"><span class="sw" style="background:{colors[i]}"></span><span class="nm">'
                 f'{_e(name)}</span><span class="vv">{_e(shown)}</span><span class="pc">{share:.0%}</span></div>')
        angle = a1
    svg = (f'<svg viewBox="0 0 160 160" width="150" height="150" role="img" aria-label="{_e(title)}">{wedges}'
           f'<circle cx="{cx}" cy="{cy}" r="38" fill="var(--surface)"/><text x="{cx}" y="{cy - 2}" '
           f'text-anchor="middle" fill="var(--ink)" font-size="17" font-weight="700">{_e(total_text)}</text>'
           f'<text x="{cx}" y="{cy + 14}" text-anchor="middle" fill="var(--muted)" font-size="10">total</text></svg>')
    return head(title, sub) + f'<div class="donut-wrap">{svg}<div class="donut-legend">{rows}</div></div>'


def _ticks(labels: list[str], most: int = 8) -> set[int]:
    step = max(1, -(-len(labels) // most))
    keep = set(range(0, len(labels), step))
    keep.add(len(labels) - 1)
    return keep


def line(labels: list[str], series: list[tuple[str, list[float], list[str]]], *, title: str,
         sub: str | None = None, axis_text=None) -> str:
    """A trend: one series gets the concept's soft area; two or three share the axis with a legend."""
    values = [v for _, vals, _ in series for v in vals if v is not None]
    if not values or not labels:
        return head(title, sub)
    lo, hi = min(values), max(values)
    pad = (hi - lo) * 0.12 or abs(hi) * 0.1 or 1.0
    ymin, ymax = lo - pad, hi + pad
    if lo >= 0 and ymin < 0:
        ymin = 0.0
    x0, x1, y0, y1, n = 46, 350, 20, 170, len(labels)

    def xs(i):
        return x0 + (x1 - x0) * (i / (n - 1) if n > 1 else 0.5)

    def ys(v):
        return y1 - (y1 - y0) * ((v - ymin) / ((ymax - ymin) or 1))

    axis_text = axis_text or (lambda v: f"{v:,.3g}")
    grid = "".join(f'<line x1="{x0}" y1="{y0 + (y1 - y0) * f:.1f}" x2="{x1}" y2="{y0 + (y1 - y0) * f:.1f}" '
                   f'stroke="var(--grid)" stroke-width="1"/>' for f in (0, .33, .66, 1))
    ylab = "".join(f'<text x="{x0 - 6}" y="{y + 4:.1f}" fill="var(--muted)" font-size="10" text-anchor="end">'
                   f'{_e(axis_text(v))}</text>' for v, y in ((ymax, y0), ((ymax + ymin) / 2, (y0 + y1) / 2),
                                                             (ymin, y1)))
    keep = _ticks(labels)
    xlab = "".join(f'<text x="{xs(i):.1f}" y="188" fill="var(--muted)" font-size="10" text-anchor="middle">'
                   f'{_e(lab)}</text>' for i, lab in enumerate(labels) if i in keep)
    marks = ""
    for j, (name, vals, shown) in enumerate(series):
        color = SERIES[j % len(SERIES)]
        pts = [(xs(i), ys(v)) for i, v in enumerate(vals) if v is not None]
        if not pts:
            continue
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        if len(series) == 1:
            area = f"M{poly.replace(' ', ' L')} L{pts[-1][0]:.1f},{y1} L{pts[0][0]:.1f},{y1} Z"
            marks += f'<path d="{area}" fill="var(--s1-soft)" opacity=".45"/>'
        marks += (f'<polyline points="{poly}" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" '
                  f'stroke-linejoin="round"/>')
        dots = len(pts) <= 24
        for i, v in enumerate(vals):
            if v is None or not dots:
                continue
            marks += (f'<circle cx="{xs(i):.1f}" cy="{ys(v):.1f}" r="4" fill="var(--surface)" stroke="{color}" '
                      f'stroke-width="2"><title>{_e(name)} · {_e(labels[i])}: {_e(shown[i])}</title></circle>')
        last = next((i for i in range(len(vals) - 1, -1, -1) if vals[i] is not None), None)
        if last is not None:
            marks += (f'<text x="{min(x1, xs(last)):.1f}" y="{ys(vals[last]) - 8:.1f}" fill="var(--ink)" '
                      f'font-size="11" font-weight="700" text-anchor="end">{_e(shown[last])}</text>')
    svg = (f'<svg viewBox="0 0 360 200" width="100%" height="200" role="img" aria-label="{_e(title)}">{grid}'
           f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="var(--baseline)"/>{ylab}{xlab}{marks}</svg>')
    keys = legend([(name, SERIES[j % len(SERIES)]) for j, (name, _, _) in enumerate(series)]) \
        if len(series) > 1 else ""
    return head(title, sub) + svg + keys


def scatter(points: list[tuple[str, float, float, str]], *, title: str, sub: str | None = None, xlab: str,
            ylab: str, ref_line: bool = False, ref_text: str = "1 : 1", axis_text=None) -> str:
    """Points of (name, x, y, tooltip); a dashed diagonal when both axes share a unit."""
    pts = [(n, x, y, t) for n, x, y, t in points if x is not None and y is not None]
    if not pts:
        return head(title, sub)
    xs_, ys_ = [p[1] for p in pts], [p[2] for p in pts]
    if ref_line:  # one shared scale so the diagonal is the 1 : 1 line
        lo, hi = min(min(xs_), min(ys_)), max(max(xs_), max(ys_))
        span = (hi - lo) * 0.08 or 1.0
        xlo = ylo = lo - span
        xhi = yhi = hi + span
    else:
        xspan = (max(xs_) - min(xs_)) * 0.08 or 1.0
        yspan = (max(ys_) - min(ys_)) * 0.08 or 1.0
        xlo, xhi, ylo, yhi = min(xs_) - xspan, max(xs_) + xspan, min(ys_) - yspan, max(ys_) + yspan
    x0, x1, y0, y1 = 48, 352, 16, 168

    def X(v):
        return x0 + (x1 - x0) * (v - xlo) / ((xhi - xlo) or 1)

    def Y(v):
        return y1 - (y1 - y0) * (v - ylo) / ((yhi - ylo) or 1)

    axis_text = axis_text or (lambda v: f"{v:,.3g}")
    grid = "".join(f'<line x1="{x0 + (x1 - x0) * f:.1f}" y1="{y0}" x2="{x0 + (x1 - x0) * f:.1f}" y2="{y1}" '
                   f'stroke="var(--grid)"/><line x1="{x0}" y1="{y0 + (y1 - y0) * f:.1f}" x2="{x1}" '
                   f'y2="{y0 + (y1 - y0) * f:.1f}" stroke="var(--grid)"/>' for f in (0, .5, 1))
    ref = ""
    if ref_line:
        ref = (f'<line x1="{X(xlo):.1f}" y1="{Y(ylo):.1f}" x2="{X(xhi):.1f}" y2="{Y(yhi):.1f}" '
               f'stroke="var(--baseline)" stroke-width="1.5" stroke-dasharray="4 4"/>'
               f'<text x="{X(xhi) - 4:.1f}" y="{Y(yhi) + 14:.1f}" '
               f'fill="var(--muted)" font-size="9" text-anchor="end">{_e(ref_text)}</text>')
    dots = "".join(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="6" fill="var(--s1)" fill-opacity=".85" '
                   f'stroke="var(--surface)" stroke-width="1.5"><title>{_e(t)}</title></circle>' for _, x, y, t in pts)
    axes = (f'<text x="{(x0 + x1) / 2}" y="194" fill="var(--muted)" font-size="10" text-anchor="middle">{_e(xlab)}'
            f'</text><text x="12" y="{(y0 + y1) / 2}" fill="var(--muted)" font-size="10" text-anchor="middle" '
            f'transform="rotate(-90 12 {(y0 + y1) / 2})">{_e(ylab)}</text>'
            f'<text x="{x0}" y="182" fill="var(--muted)" font-size="9" text-anchor="middle">{_e(axis_text(xlo))}</text>'
            f'<text x="{x1}" y="182" fill="var(--muted)" font-size="9" text-anchor="middle">'
            f'{_e(axis_text(xhi))}</text>')
    svg = (f'<svg viewBox="0 0 372 200" width="100%" height="210" role="img" aria-label="{_e(title)}">{grid}'
           f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="var(--baseline)"/><line x1="{x0}" y1="{y0}" '
           f'x2="{x0}" y2="{y1}" stroke="var(--baseline)"/>{ref}{dots}{axes}</svg>')
    return head(title, sub) + svg


def grid(headers: list[str], rows: list[list[str]], *, title: str = "Detail", note: str | None = None,
         numeric: list[bool] | None = None, raw: list[list] | None = None) -> str:
    """The detail table: first column bold, numbers right-aligned in tabular figures, every column sortable.

    A header is a button; theme.INTERACTIONS_JS sorts the rows when the table is drawn with scripts allowed.
    ``raw`` holds each cell's sort key (the number or ISO date behind "$1.2M" or "Jan 2025"); a cell without
    one sorts on its text, and empty cells go last either way.
    """
    numeric = numeric or [i > 0 for i in range(len(headers))]
    align = ["right" if n else "left" for n in numeric]
    thead = "".join(f'<th data-num="{int(numeric[i])}" style="text-align:{align[i]}">'
                    f'<button class="sortbtn" type="button" title="Sort by {_e(h)}">{_e(h)}</button></th>'
                    for i, h in enumerate(headers))

    def cell(i: int, text: str, key) -> str:
        sort = f' data-v="{_e(key)}"' if key is not None else ""
        return f'<td style="text-align:{align[i]}"{sort}>{_e(text)}</td>'

    keys = raw or [[None] * len(row) for row in rows]
    body = "".join("<tr>" + "".join(cell(i, c, keys[r][i]) for i, c in enumerate(row)) + "</tr>"
                   for r, row in enumerate(rows))
    sub = f' <span style="font-weight:500;color:var(--muted);font-size:12px">· {_e(note)}</span>' if note else ""
    return (f'<div class="ct">{_e(title)}{sub}</div><div class="gridwrap"><table class="grid" data-sortable="1">'
            f'<thead><tr>{thead}</tr></thead><tbody>{body}</tbody></table></div>')


def histogram(values: list[float], threshold: float, *, title: str, sub: str | None = None, bins: int = 20) -> str:
    """Vertical bars of probabilities 0-1 with the decision threshold dashed (the risk page's batch view)."""
    counts = [0] * bins
    for v in values:
        counts[min(bins - 1, max(0, int(v * bins)))] += 1
    top = max(counts) or 1
    x0, x1, y0, y1 = 36, 350, 14, 168
    width = (x1 - x0) / bins
    bars = ""
    for i, c in enumerate(counts):
        h = (y1 - y0) * c / top
        color = "var(--critical)" if (i + 0.5) / bins >= threshold else "var(--s1)"
        bars += (f'<rect x="{x0 + i * width + 1:.1f}" y="{y1 - h:.1f}" width="{width - 2:.1f}" height="{h:.1f}" '
                 f'rx="2" fill="{color}"><title>{i / bins:.0%}–{(i + 1) / bins:.0%}: {c:,} swipes</title></rect>')
    tx = x0 + (x1 - x0) * threshold
    marks = (f'<line x1="{tx:.1f}" y1="{y0 - 6}" x2="{tx:.1f}" y2="{y1}" stroke="var(--baseline)" stroke-width="2" '
             f'stroke-dasharray="4 4"/><text x="{tx:.1f}" y="{y0 - 8 + 4}" fill="var(--muted)" font-size="10" '
             f'text-anchor="middle">threshold {threshold:.0%}</text>')
    xlab = "".join(f'<text x="{x0 + (x1 - x0) * f:.1f}" y="186" fill="var(--muted)" font-size="10" '
                   f'text-anchor="middle">{f:.0%}</text>' for f in (0, .25, .5, .75, 1))
    svg = (f'<svg viewBox="0 0 360 200" width="100%" height="200" role="img" aria-label="{_e(title)}">'
           f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="var(--baseline)"/>{bars}{marks}{xlab}</svg>')
    return head(title, sub) + svg + legend([("below threshold", "var(--s1)"), ("likely denied", "var(--critical)")])


def rowgrid(blocks: list[tuple[float, str]]) -> str:
    """One layout row: blocks of (fr, html) side by side (stacks under 900px, like the concept)."""
    cols = " ".join(f"{fr:g}fr" for fr, _ in blocks)
    return f'<div class="rowgrid" style="grid-template-columns:{cols}">' + "".join(h for _, h in blocks) + "</div>"
