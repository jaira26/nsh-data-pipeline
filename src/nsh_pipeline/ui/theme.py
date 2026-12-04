"""Look and small HTML pieces of the app: an editorial "annual report" for health-benefits finance.

Warm paper, ink text, a double rule under each page's masthead, Fraunces for headlines and figures,
IBM Plex Mono for SQL and the provenance strip. The provenance strip under every answer is the app's
signature: it says which SQL, data version and model produced the numbers, because the platform's promise
is that every number comes from the warehouse, never from the LLM. Fonts and base colours are in
.streamlit/config.toml; this file adds the layout pieces Streamlit has no setting for.
"""
from __future__ import annotations

from html import escape

CSS = """
<style>
:root { --ink:#1b1d22; --ink-2:#5b5d63; --ink-3:#8a8b8f; --rule:#e2ddd1; --paper:#fbf9f4; --card:#fffdf8;
        --accent:#1f4e79; --green:#1f6b4f; --amber:#8a5300; --red:#b42318; --blue:#1f4e79; }
.block-container { padding-top: 2.4rem; max-width: 1180px; }
.nsh-eyebrow { font: 600 0.7rem/1.2 'Public Sans', sans-serif; letter-spacing: .16em; text-transform: uppercase;
               color: var(--ink-2); }
.nsh-title { font-family: 'Fraunces', serif; font-weight: 500; font-size: 2.7rem; line-height: 1.04;
             letter-spacing: -0.015em; color: var(--ink); margin: .4rem 0 .5rem; }
.nsh-deck { color: var(--ink-2); font-size: 1.02rem; line-height: 1.5; max-width: 46rem; }
.nsh-rule { border-top: 3px double var(--ink); margin: 1.15rem 0 1.3rem; }
.nsh-question { font-family: 'Fraunces', serif; font-style: italic; font-size: 1.02rem; color: var(--ink-2); }
.nsh-headline { font-family: 'Fraunces', serif; font-weight: 500; font-size: 1.42rem; line-height: 1.32;
                color: var(--ink); margin: .25rem 0 .7rem; max-width: 52rem; }
.nsh-note { color: var(--ink-2); font-size: .95rem; line-height: 1.5; margin: .3rem 0 .4rem; }
.nsh-provenance { font-family: 'IBM Plex Mono', monospace; font-size: .74rem; line-height: 1.6; color: var(--ink-2);
                  border-top: 1px dashed var(--rule); padding-top: .55rem; margin-top: .7rem; }
.nsh-provenance b { color: var(--ink); font-weight: 500; }
.nsh-provenance .mark { color: var(--accent); }
.nsh-kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
            border-top: 1px solid var(--ink); border-bottom: 1px solid var(--rule); margin: .5rem 0 .8rem; }
.nsh-kpi { padding: .75rem 1rem .85rem 0; }
.nsh-kpi + .nsh-kpi { border-left: 1px solid var(--rule); padding-left: 1rem; }
.nsh-kpi-label { font: 600 .68rem/1.3 'Public Sans', sans-serif; letter-spacing: .12em; text-transform: uppercase;
                 color: var(--ink-2); }
.nsh-kpi-value { font-family: 'Fraunces', serif; font-weight: 500; font-size: 2.15rem; line-height: 1.15;
                 color: var(--ink); font-variant-numeric: tabular-nums lining-nums; margin-top: .2rem; }
.nsh-kpi-context { color: var(--ink-3); font-size: .8rem; margin-top: .1rem; }
.nsh-badge { display: inline-block; font: 600 .64rem/1 'Public Sans', sans-serif; letter-spacing: .12em;
             text-transform: uppercase; padding: .32rem .5rem .28rem; border-radius: 2px; border: 1px solid;
             vertical-align: middle; margin-left: .5rem; }
.nsh-badge.ok { color: var(--green); border-color: #b9dccd; background: #eef7f2; }
.nsh-badge.clarify { color: var(--blue); border-color: #c4d5e8; background: #eef3f9; }
.nsh-badge.refused { color: var(--amber); border-color: #ead2a8; background: #fbf3e4; }
.nsh-badge.failed { color: var(--red); border-color: #f0c2bd; background: #fcefed; }
.nsh-badge.cached { color: var(--ink-2); border-color: var(--rule); background: transparent; }
.nsh-side-name { font-family: 'Fraunces', serif; font-size: 1.05rem; color: var(--ink); }
.nsh-side-meta { font-family: 'IBM Plex Mono', monospace; font-size: .72rem; color: var(--ink-2); line-height: 1.7; }
.nsh-meter { position: relative; height: 12px; background: #ece7dc; border-radius: 6px; margin: .9rem 0 1.6rem; }
.nsh-meter-fill { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 6px; }
.nsh-meter-tick { position: absolute; top: -6px; bottom: -6px; width: 2px; background: var(--ink); }
.nsh-meter-label { position: absolute; top: 18px; transform: translateX(-50%); font: 500 .7rem 'IBM Plex Mono',
                   monospace; color: var(--ink-2); white-space: nowrap; }
[class*="st-key-answer-"] { border-top: 2px solid var(--ink); padding-top: 1rem; margin-top: 1.4rem;
                            animation: nsh-rise .35s ease-out both; }
[class*="st-key-tpl-"], [class*="st-key-saved-"] { background: var(--card); }
[class*="st-key-tpl-"] .nsh-side-name { min-height: 2.7em; }
[class*="st-key-tpl-"] [data-testid="stCaptionContainer"] { min-height: 7.8em; }
[class*="st-key-tpl-"] .stButton button, [class*="st-key-saved-"] .stButton button { font-weight: 600; }
.stTabs [data-baseweb="tab"] { font-weight: 600; letter-spacing: .02em; }
@keyframes nsh-rise { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }
@media (prefers-reduced-motion: reduce) { [class*="st-key-answer-"] { animation: none; } }
</style>
"""

STATUS_LABELS = {"ok": "Answered", "clarify": "Needs detail", "refused": "Refused", "failed": "Failed"}


def masthead(eyebrow: str, title: str, deck: str) -> str:
    return (f'<div class="nsh-eyebrow">{escape(eyebrow)}</div><div class="nsh-title">{escape(title)}</div>'
            f'<div class="nsh-deck">{escape(deck)}</div><div class="nsh-rule"></div>')


def badge(status: str, text: str | None = None) -> str:
    return f'<span class="nsh-badge {escape(status)}">{escape(text or STATUS_LABELS.get(status, status))}</span>'


def question_line(question: str, status: str, cached: bool = False) -> str:
    extra = badge("cached", "From cache") if cached else ""
    return f'<div class="nsh-question">“{escape(question)}”{badge(status)}{extra}</div>'


def headline(text: str) -> str:
    return f'<div class="nsh-headline">{escape(text)}</div>'


def note(text: str) -> str:
    return f'<div class="nsh-note">{escape(text)}</div>'


def kpis(items: list[tuple[str, str]], context: str | None = None) -> str:
    tiles = "".join(f'<div class="nsh-kpi"><div class="nsh-kpi-label">{escape(name)}</div>'
                    f'<div class="nsh-kpi-value">{escape(value)}</div></div>' for name, value in items)
    tail = f'<div class="nsh-kpi-context">{escape(context)}</div>' if context else ""
    return f'<div class="nsh-kpis">{tiles}</div>{tail}'


def provenance(answer: dict) -> str:
    """The strip under every answer: where the numbers came from."""
    parts = []
    if answer.get("sql"):
        parts.append('<span class="mark">◆</span> Computed by <b>SQL on governed views</b>')
    if answer.get("data_version"):
        parts.append(f"data <b>{escape(str(answer['data_version']))}</b>")
    if answer.get("model"):
        parts.append(f"engine <b>{escape(str(answer['model']))}</b>")
    if answer.get("prompt_version"):
        parts.append(f"prompt {escape(str(answer['prompt_version']))}")
    if answer.get("row_count") is not None and answer.get("status") == "ok":
        parts.append(f"{int(answer['row_count']):,} rows")
    parts.append(f"{float(answer.get('latency_ms') or 0):,.0f} ms" + (" · cached" if answer.get("cached") else ""))
    parts.append(f"request {escape(str(answer.get('request_id', ''))[:8])}")
    return f'<div class="nsh-provenance">{" · ".join(parts)}</div>'


def meter(probability: float, threshold: float, color: str) -> str:
    """A horizontal 0-100% bar with the decision threshold marked."""
    p, t = max(0.0, min(1.0, probability)), max(0.0, min(1.0, threshold))
    return (f'<div class="nsh-meter"><div class="nsh-meter-fill" style="width:{p * 100:.1f}%;background:{color}">'
            f'</div><div class="nsh-meter-tick" style="left:{t * 100:.1f}%"></div>'
            f'<div class="nsh-meter-label" style="left:{t * 100:.1f}%">threshold {t:.0%}</div></div>')
