"""The app: NSH's design concept (02-design-concept.html) in Streamlit. Entry point: ui/app.py.

    top bar     brand · Role (and "view as" on local runs) · Scope · PHI-minimized · Theme
    banner      what the platform does, in one line
    left rail   New report · Ask anything · recent answers · saved recipes · data awareness counts · domains ·
                Denial risk
    centre      ask       ask box and suggestions, the agent pipeline with its reasoning and query, the report
                gallery   report types (all, or one domain) and the saved recipes
                catalog   source tables, governed views, metrics and glossary (the semantic layer)
                risk      the Phase 2 denial model (internal users)
    right       Trust & governance: sources, access scope, validation, confidence, hazards; Save, Schedule, Export

Everything goes through the Ask API (client.py); the app never touches the database or a model itself. The
report body is composed by compose.py from the widget kit in widgets.py; theme.py carries the concept's CSS.
"""
from __future__ import annotations

import io
import os
import re
import time
from datetime import datetime

import pandas as pd
import streamlit as st

from nsh_pipeline.api.presentation import label
from nsh_pipeline.api.provenance import PIPELINE
from nsh_pipeline.ui import theme
from nsh_pipeline.ui import widgets as w
from nsh_pipeline.ui.client import IAP_HEADER, ApiClient, ApiError, start_local_api, token_from_env
from nsh_pipeline.ui.compose import compose, narrative, title_of
from nsh_pipeline.ui.export import to_csv, to_excel
from nsh_pipeline.ui.followup import can_follow_up, request_for, suggestions
from nsh_pipeline.ui.story import story_html

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
SUGGESTIONS = 5
RECENT_KEPT, RECENT_SHOWN = 10, 5
STATUS_ICON = {"ok": "✓", "clarify": "?", "refused": "⊘", "failed": "✕"}
ROLE_TEXT = {"internal": "Internal analyst", "broker": "Broker", "client": "Client admin"}
DOMAIN_TEXT = {"cards": "Cards & swipes", "reserves": "Reserves & MLR", "claims": "Claims", "support": "Member support",
               "billing": "Billing", "eligibility": "Eligibility", "other": "Other"}
CATALOG_TABS = (("sources", "Source tables"), ("views", "Governed views"), ("metrics", "Metrics"),
                ("glossary", "Glossary"))
BANNER = ("<b>Agentic reporting on the governed warehouse</b> — ask in plain English; each question becomes SQL "
          "that the guard checks before it runs, and each report composes its <b>own widget layout</b> from the "
          "shape of its result. Every number is computed by the database, never written by the model.")


# --- connection and session state --------------------------------------------------------------------

@st.cache_resource(show_spinner="Starting the local Ask API…")
def _local_api(params_path: str) -> str:  # pragma: no cover - starts a server
    from nsh_pipeline.config import load_params

    return start_local_api(load_params(params_path))


def get_client() -> ApiClient:
    """The session's API client: ARP_API_URL on Cloud Run, else an API started in this process."""
    if "api_client" not in st.session_state:  # pragma: no cover - tests inject their own client
        url = os.environ.get("ARP_API_URL") or _local_api(os.environ.get("ARP_PARAMS", "params.yaml"))
        token = token_from_env() if os.environ.get("ARP_API_URL") else None   # the private API on Cloud Run
        st.session_state.api_client = ApiClient(url, identity=st.context.headers.get(IAP_HEADER), token=token)
    return st.session_state.api_client


def _state(key: str, default):
    if key not in st.session_state:
        st.session_state[key] = default
    return st.session_state[key]


def _cached(key: str, fetch):
    """A per-session copy of an API read that does not change while the app runs (whoami, catalog, ...)."""
    if st.session_state.get(key) is None:
        st.session_state[key] = fetch()
    return st.session_state[key]


def _templates(client: ApiClient) -> list[dict]:
    return _cached("templates", client.templates)


def _catalog(client: ApiClient) -> dict:
    try:
        return _cached("catalog", client.catalog)
    except ApiError:
        return {}


def show_html(body: str) -> None:
    """HTML that may hold the widget kit's inline SVG charts.

    st.html sanitizes with DOMPurify's HTML-only profile, which drops <svg>. st.markdown with unsafe_allow_html
    keeps it, and an HTML block without blank lines is not parsed as Markdown ("$" stays a dollar sign). The
    HTML is built by widgets.py and compose.py from escaped values only.
    """
    if "<svg" not in body:
        st.html(body)
        return
    st.markdown(" ".join(body.split("\n")), unsafe_allow_html=True)


def _toast(text: str, ok: bool = True) -> None:
    st.toast(("✓ " if ok else "") + text, icon=None if ok else ":material/error:")


# --- navigation callbacks ----------------------------------------------------------------------------

def _go(view: str, **extra) -> None:
    st.session_state.view = view
    for key, value in extra.items():
        st.session_state[key] = value


def _new_report() -> None:
    st.session_state.update(view="ask", answer=None, q="")


def _queue(question: str, name: str | None = None, history: list[dict] | None = None,
           report_id: str | None = None, thread: list[str] | None = None, parent: str | None = None) -> None:
    """Ask (or re-run a saved report) on the next run; the ask view shows the pipeline while it runs.
    A follow-up also carries its thread (the questions typed so far) and its parent answer's request id."""
    st.session_state.pending = {"question": question, "name": name, "history": history, "report_id": report_id,
                                "thread": thread, "parent": parent}
    st.session_state.view = "ask"
    st.session_state.q = question


def _queue_followup(answer: dict, key: str | None, text: str | None = None) -> None:
    """A follow-up on the report on screen (typed, or a suggestion chip): a new, fully checked answer."""
    followup = (text or st.session_state.get(key or "") or "").strip()
    if followup and can_follow_up(answer):
        _queue(**request_for(answer, followup, title_of(answer, answer.get("_name"))))


def _reopen(request_id: str) -> None:
    """Show an answer from this session's Recent list again (no new query)."""
    answer = next((a for a in st.session_state.get("recent") or [] if a.get("request_id") == request_id), None)
    if answer:
        st.session_state.update(view="ask", answer=answer, q=answer.get("question") or "")


def _remember(answer: dict) -> None:
    """Keep the answer at the top of the session's Recent list (one entry per question and report name)."""
    same = (answer.get("question"), answer.get("_name"))
    recent = [a for a in st.session_state.get("recent") or [] if (a.get("question"), a.get("_name")) != same]
    st.session_state.recent = [answer, *recent][:RECENT_KEPT]


def _queue_typed() -> None:
    question = (st.session_state.get("q") or "").strip()
    if question:
        _queue(question)


def _queue_reply(answer: dict, key: str) -> None:
    reply = (st.session_state.get(key) or "").strip()
    if reply:
        history = [{"role": "user", "content": answer["question"]},
                   {"role": "assistant", "content": answer.get("clarification") or ""}]
        _queue(reply, history=history)


def _toggle_theme() -> None:
    mode = "light" if st.session_state.get("mode") == "dark" else "dark"
    st.session_state.mode = mode
    st.query_params["theme"] = mode


def _toggle_rank() -> None:
    st.session_state.rank = "alpha" if st.session_state.get("rank") == "value" else "value"


def _toggle_layout() -> None:
    """The display switch: the composed charts or the table alone. Same data, no new query."""
    st.session_state.layout = "auto" if st.session_state.get("layout") == "table" else "table"


def _switch_user() -> None:
    user = st.session_state.get("view_as")
    get_client().set_user(user)
    for key in ("me", "answer", "pending"):
        st.session_state.pop(key, None)
    _toast(f"Viewing as {user}")


def _send_feedback(request_id: str, key: str) -> None:
    rating = st.session_state.get(key)
    if rating is None:
        return
    try:
        get_client().feedback(request_id, "up" if rating == 1 else "down")
        _toast("Thanks: feedback recorded")
    except ApiError as error:
        _toast(f"Feedback not recorded: {error.detail}", ok=False)


def _save_current(name_key: str | None = None) -> None:
    """Save the report on screen as a recipe under the name typed (else its title). The SQL is kept, so a re-run
    computes the same query."""
    answer = st.session_state.get("answer") or {}
    if answer.get("_report_id"):
        _toast("Already in your saved recipes")
        return
    typed = (st.session_state.get(name_key) or "").strip() if name_key else ""
    name = (typed or title_of(answer, answer.get("_name")))[:120]
    try:
        report = get_client().save_report(name, answer["question"], answer["sql"], answer.get("chart"))
        answer.update(_report_id=report["id"], _name=name)
        _toast(f"Saved to recipes · {name}")
    except ApiError as error:
        _toast(f"Not saved: {error.detail}", ok=False)


def _delete_report(report_id: str) -> None:
    try:
        get_client().delete_report(report_id)
        _toast("Recipe deleted")
    except ApiError as error:
        _toast(f"Not deleted: {error.detail}", ok=False)


# --- small texts -------------------------------------------------------------------------------------

def role_text(me: dict) -> str:
    return ROLE_TEXT.get(me.get("role"), (me.get("role") or "unknown").capitalize())


def scope_text(me: dict) -> str:
    total = me.get("clients_total")
    if me.get("role") == "internal":
        return f"All clients ({total})" if total else "All clients"
    n = len(me.get("client_ids") or [])
    return f"My clients ({n})"


def domain_text(domain: str | None) -> str:
    return DOMAIN_TEXT.get(domain or "other", (domain or "other").replace("_", " ").capitalize())


def md_text(text: str) -> str:
    """User text (a recipe name, a question) safe in a button label, which Streamlit renders as Markdown."""
    return re.sub(r"([\\`*_\[\]<>$~#|])", r"\\\1", text)


def _when(iso: str | None) -> str:
    """A scheduled time as "Mon 7 Dec, 07:00 UTC" ("" when there is none)."""
    if not iso:
        return ""
    moment = datetime.fromisoformat(iso)
    return f"{moment:%a} {moment.day} {moment:%b}, {moment:%H:%M} UTC"


def _schedule_text(report: dict) -> str:
    schedule = report.get("schedule")
    if not schedule:
        return "Not scheduled"
    when = {"daily": "Every day", "weekly": f"Every {WEEKDAYS[schedule.get('weekday', 0)]}",
            "monthly": f"Monthly on day {schedule.get('day', 1)}"}[schedule["frequency"]]
    to = ", ".join(schedule.get("recipients") or []) or "no recipients"
    return f"{when} at {schedule.get('hour_utc', 7):02d}:00 UTC → {to}"


# --- top bar, banner, rail ---------------------------------------------------------------------------

def topbar(me: dict) -> None:
    with st.container(horizontal=True, key="topbar", vertical_alignment="center", gap="small"):
        st.html(theme.brand(), width="stretch")
        with st.popover(f"Role **{role_text(me)}**", key="role-chip"):
            st.html(theme.who(me, role_text(me)))
            switchable = me.get("switchable_users") or []
            if switchable:
                ids = [u["user_id"] for u in switchable]
                roles = {u["user_id"]: u["role"] for u in switchable}
                if st.session_state.get("view_as") not in ids:
                    st.session_state.view_as = me["user_id"] if me["user_id"] in ids else ids[0]
                st.selectbox("View as (local runs only)", ids, key="view_as", on_change=_switch_user,
                             format_func=lambda u: f"{u} · {ROLE_TEXT.get(roles[u], roles[u])}")
                st.caption("Switch users to see the guard scope a broker or client. Behind IAP the role always "
                           "comes from the sign-in.")
            else:
                st.caption("Your role comes from your sign-in; the API applies it to every query.")
        with st.popover(f"Scope **{scope_text(me)}**", key="scope-chip"):
            if me.get("role") == "internal":
                st.html(f'<div class="who">Internal users see <b>all {me.get("clients_total") or ""} clients</b>. '
                        "Excluded demo and test organisations are filtered by the guard.</div>")
            else:
                ids = "".join(f"<br><code>{c}</code>" for c in me.get("client_ids") or [])
                st.html(f'<div class="who">Your role sees <b>{len(me.get("client_ids") or [])} '
                        f'client{"s" if len(me.get("client_ids") or []) != 1 else ""}</b>:{ids}<br><br>'
                        "The guard injects this tenant filter into every query, server-side.</div>")
        st.html(theme.phi_chip(), width="content")
        st.button("◐ Theme", key="theme-btn", on_click=_toggle_theme)


def rail(me: dict, catalog: dict, reports: list[dict]) -> None:
    st.button("＋ New report", key="nav-new", on_click=_new_report, width="stretch")
    st.button("✦ Ask anything", key="nav-ask", on_click=_go, args=("ask",), width="stretch")
    recent = (st.session_state.get("recent") or [])[:RECENT_SHOWN]
    if recent:
        st.html(theme.grp("Recent"))
    for answer in recent:
        title = title_of(answer, answer.get("_name")) if answer.get("status") == "ok" else answer.get("question")
        st.button(f"{STATUS_ICON.get(answer.get('status'), '·')} {md_text(title or 'Untitled')}",
                  key=f"nav-recent-{answer['request_id']}", width="stretch", on_click=_reopen,
                  args=(answer["request_id"],), help=f"“{answer.get('question')}” · {answer.get('status')}")
    st.html(theme.grp("Saved recipes"))
    for report in reports[:8]:
        upcoming = _when(report.get("next_run_at"))
        st.button(f"{'◷' if report.get('schedule') else '◱'} {md_text(report['name'])}",
                  key=f"nav-saved-{report['id']}", width="stretch", on_click=_queue,
                  args=(report["question"], report["name"]), kwargs={"report_id": report["id"]},
                  help=_schedule_text(report) + (f" · next run {upcoming}" if upcoming else ""))
    if not reports:
        st.html(theme.rail_note("None yet: save a report from the governance panel."))
    st.button("▦ All reports", key="nav-gallery", on_click=_go, args=("gallery",), kwargs={"domain": None},
              width="stretch")
    st.html(theme.grp("Data awareness"))
    with st.container(key="sem"):
        counts = {"sources": len(catalog.get("sources") or []), "views": len(catalog.get("views") or []),
                  "metrics": len(catalog.get("metrics") or []), "glossary": len(catalog.get("glossary") or [])}
        names = {"sources": "Source tables", "views": "Governed views", "metrics": "Defined metrics",
                 "glossary": "Glossary terms"}
        for tab, name in names.items():
            st.button(f"{name} `{counts[tab]}`", key=f"nav-cat-{tab}", on_click=_go, args=("catalog",),
                      kwargs={"tab": tab}, width="stretch")
        st.html(theme.phi_row())
    domains = [d for d in catalog.get("domains") or [] if d.get("templates")]
    if domains:
        st.html(theme.grp("Domains"))
        for domain in domains:
            st.button(f"◷ {domain_text(domain['name'])}", key=f"nav-dom-{domain['name']}", on_click=_go,
                      args=("gallery",), kwargs={"domain": domain["name"]}, width="stretch")
    if me.get("can_predict"):
        st.html(theme.grp("Models"))
        st.button("◔ Denial risk", key="nav-risk", on_click=_go, args=("risk",), width="stretch")


def active_keys(view: str) -> tuple[str, ...]:
    if view == "ask":
        answer = st.session_state.get("answer") or {}
        return ("nav-ask", f"nav-recent-{answer['request_id']}") if answer.get("request_id") else ("nav-ask",)
    if view == "gallery":
        domain = st.session_state.get("domain")
        return (f"nav-dom-{domain}",) if domain else ("nav-gallery",)
    if view == "catalog":
        tab = st.session_state.get("tab", "views")
        return f"nav-cat-{tab}", f"tab-{tab}"
    return ("nav-risk",) if view == "risk" else ()


# --- ask view ----------------------------------------------------------------------------------------

def ask_view(me: dict, templates: list[dict]) -> dict | None:
    """The ask card, then the pipeline and the report (or the empty state). Returns the composed report."""
    with st.container(key="card-ask"):
        with st.form("ask", border=False, enter_to_submit=True):
            with st.container(horizontal=True, key="askrow"):
                with st.container(key="askbox"):
                    st.text_input("Question", key="q", placeholder="Ask for a report in plain English…",
                                  label_visibility="collapsed")
                    st.html(theme.hint("Natural language or pick a recipe · the platform maps your words to governed "
                                       "views and defined metrics, then picks the widgets"))
                st.form_submit_button("Generate ▸", on_click=_queue_typed)
        with st.container(horizontal=True, key="suggest"):
            for i, template in enumerate(templates[:SUGGESTIONS]):
                st.button(template["name"], key=f"sug-{i}", on_click=_queue, args=(template["question"],
                                                                                   template["name"]))
    _run_pending()
    answer = st.session_state.get("answer")
    if not answer:
        with st.container(key="card-empty"):
            example = templates[0]["name"] if templates else "a report type"
            st.html(theme.empty_state("Ask a question to generate a report",
                                      "Each answer composes its own layout from the shape of its result — try "
                                      f"“{example}” (trend) or a rate by category (ranked and diverging bars)."))
        return None
    composed = compose(answer, st.session_state.get("rank", "value"), st.session_state.get("layout", "auto"))
    with st.container(key="card-pipeline"):
        st.html(pipeline_html(answer, me, composed) + theme.INTERACTIONS_JS, unsafe_allow_javascript=True)
    with st.container(key="card-report"):
        report_card(answer, me, composed)
    return composed


def _run_pending() -> None:
    pending = st.session_state.pop("pending", None)
    if not pending:
        return
    slot = st.empty()
    with slot.container(key="card-running"):
        st.html('<div class="eyebrow" style="margin-bottom:10px">Agent pipeline · governed &amp; auditable</div>'
                + theme.steps([{"name": name} for name in PIPELINE], running=2)
                + theme.hint(f"“{pending['question']}” — writing the SQL, checking it and running it on the "
                             "warehouse…"))
    client, start = get_client(), time.monotonic()
    try:
        if pending.get("report_id"):
            answer = client.run_report(pending["report_id"])
        else:
            answer = client.ask(pending["question"], pending.get("history"))
    except ApiError as error:
        answer = {"request_id": f"error-{int(start * 1000)}", "question": pending["question"], "status": "failed",
                  "error": error.detail, "latency_ms": 0}
    answer.update(_name=pending.get("name"), _report_id=pending.get("report_id"),
                  _seconds=time.monotonic() - start, _thread=pending.get("thread"), _parent=pending.get("parent"))
    st.session_state.answer = answer
    st.session_state.layout = "auto"  # every new answer starts with its composed layout
    _remember(answer)
    slot.empty()
    if answer.get("status") == "ok":
        _toast(f"Report generated · {len(answer.get('rows') or [])} rows")


def pipeline_html(answer: dict, me: dict, composed: dict | None) -> str:
    """The concept's "Agent pipeline" card: the seven steps and the reasoning and generated query."""
    steps = answer.get("steps") or [{"name": name, "status": "skipped"} for name in PIPELINE]
    views = answer.get("views") or []
    source = (" + ".join(theme.code(v) for v in views) + ' <span style="color:var(--muted)">(governed views)</span>'
              if views else "—")
    measures = answer.get("measures") or []
    formula = "<br>".join(theme.code(f"{m['column']} = {m['expression']}") for m in measures[:3]) or \
        '<span style="color:var(--muted)">columns passed through, nothing computed</span>'
    layout = [b for b in (composed or {}).get("blocks", []) if b not in ("kpi tiles", "grid")]
    layout_text = (" + ".join(layout) or ("KPI tiles" if (composed or {}).get("kpis") else "—")) + \
        ' <span style="color:var(--muted)">(auto-selected for this data shape)</span>'
    basis = (f"{theme._e(role_text(me))} · {theme._e(scope_text(me))} · data "
             f"{theme.code(answer.get('data_version') or 'unknown')}"
             + (f" as of {theme._e(answer['data_as_of'])}" if answer.get("data_as_of") else ""))
    attempts = int(answer.get("attempts") or 0)
    engine = (theme.code(answer.get("model") or answer.get("engine") or "unknown")
              + (f" · prompt {theme._e(answer['prompt_version'])}" if answer.get("prompt_version") else "")
              + (f" · {attempts} attempt{'s' if attempts != 1 else ''}" if attempts else ""))
    rows = [("Source chosen", source), ("Formula", formula), ("Layout", layout_text), ("Basis", basis),
            ("Engine", engine), ("Request", theme.code(answer.get("request_id") or "—")
                                 + ' <span style="color:var(--muted)">(the audit log line for this answer)</span>')]
    if answer.get("status") != "ok":
        rows = [r for r in rows if r[0] not in ("Formula", "Layout")]
    checks = answer.get("checks") or []
    applied = any(c["status"] == "applied" and c["rule_id"] == "GUARD-TENANT-001" for c in checks)
    guarded = any(c["rule_id"].startswith(("GUARD", "RESULT")) for c in checks)
    comment = " · ".join(filter(None, [answer.get("model") or "generated SQL",
                                       "checked by nsh_pipeline.guard" if guarded else None,
                                       "tenant filter injected" if applied else None]))
    return ('<div class="eyebrow" style="margin-bottom:10px">Agent pipeline · governed &amp; auditable</div>'
            + theme.steps(steps) + story_html(answer, composed)
            + theme.trace(rows, answer.get("sql"), comment, checks))


def thread_row(answer: dict) -> None:
    """For a follow-up: the questions that led here, and a way back to the previous report."""
    thread = answer.get("_thread") or []
    if len(thread) < 2:
        return
    with st.container(horizontal=True, key="threadrow", vertical_alignment="center"):
        st.html(theme.thread(thread), width="content")
        parent = answer.get("_parent")
        if parent and any(a.get("request_id") == parent for a in st.session_state.get("recent") or []):
            st.button("↩ Previous report", key="thread-back", on_click=_reopen, args=(parent,))


def followup_box(answer: dict) -> None:
    """Ask a follow-up that changes this report, typed or from a suggestion that fits the result's shape."""
    rid = answer["request_id"]
    key = f"follow-q-{rid}"
    with st.form(f"follow-{rid}", border=False, enter_to_submit=True):
        with st.container(horizontal=True, key="followrow"):
            with st.container(key="followbox"):
                st.text_input("Follow up", key=key, label_visibility="collapsed",
                              placeholder="Follow up to change this report — e.g. “only Fully Insured”, "
                                          "“split it by month”, “top 5 only”")
            st.form_submit_button("Refine ▸", on_click=_queue_followup, args=(answer, key))
    chips = suggestions(answer)
    if chips:
        with st.container(horizontal=True, key="followchips", vertical_alignment="center"):
            st.html('<span class="fq">Try</span>', width="content")
            for i, text in enumerate(chips):
                st.button(text, key=f"followchip-{i}", on_click=_queue_followup, args=(answer, None, text))


def report_card(answer: dict, me: dict, composed: dict) -> None:
    status, rid = answer.get("status"), answer.get("request_id", "x")
    thread_row(answer)
    if status == "clarify":
        st.html(theme.report_head("One more detail, please", None, False,
                                  theme._e(answer.get("clarification") or "Could you say a little more?")))
        with st.form(f"clarify-{rid}", border=False):
            with st.container(horizontal=True, key="askrow-reply"):
                st.text_input("Your reply", key=f"reply-{rid}", placeholder="e.g. by denial rate",
                              label_visibility="collapsed")
                st.form_submit_button("Reply ▸", on_click=_queue_reply, args=(answer, f"reply-{rid}"))
        return
    if status == "refused":
        st.html(theme.status_card("This question can't be answered here",
                                  answer.get("reasons") or ["The request was refused."]))
        return
    if status != "ok":
        st.html(theme.status_card("Something went wrong answering this", [answer.get("error") or "Unknown error."]))
        return
    seconds = answer.get("_seconds")
    if seconds is None:
        seconds = (answer.get("latency_ms") or 0) / 1000
    st.html(theme.report_head(title_of(answer, answer.get("_name")), seconds, bool(answer.get("cached")),
                              narrative(answer.get("summary"))))
    with st.container(horizontal=True, key="filters", vertical_alignment="center"):
        st.html(theme.chip("Client", scope_text(me)), width="content")
        st.html(theme.chip("Data as of", answer.get("data_as_of") or "—"), width="content")
        st.html(theme.chip("Rows", f"{int(answer.get('row_count') or 0):,}"), width="content")
        if any(b in composed["blocks"] for b in ("ranked bar", "split bar")):
            rank = "by value" if st.session_state.get("rank", "value") == "value" else "A–Z"
            st.button(f"Rank **{rank}** ▾", key="chip-rank", on_click=_toggle_rank)
        if len(answer.get("rows") or []) > 1:
            shown = "table" if st.session_state.get("layout") == "table" else "charts"
            st.button(f"View **{shown}** ▾", key="chip-layout", on_click=_toggle_layout,
                      help="Switch between the composed charts and the table alone (same data, no new query)")
    if can_follow_up(answer):
        followup_box(answer)
    if not answer.get("rows"):
        st.html(theme.hazard("<b>No rows.</b> The query ran, but nothing in your client scope matches it."))
        return
    grid = f'<div class="chart" style="margin-top:14px">{composed["grid"]}</div>' if composed["grid"] else ""
    if composed["kpis"]:  # none in the table view, or for a result without numbers (st.html("") raises)
        st.html(composed["kpis"])
    if composed["rows"]:
        show_html("".join(composed["rows"]))
    if grid:
        st.html(grid + theme.INTERACTIONS_JS, unsafe_allow_javascript=True)
    if answer.get("truncated"):
        st.html(theme.hint(f"Showing {len(answer.get('rows') or []):,} of {int(answer['row_count']):,} rows; "
                           "the export holds the rows shown."))
    st.html(theme.widget_kit(composed["blocks"]))
    with st.container(horizontal=True, key="fbrow", vertical_alignment="center"):
        st.html('<span class="fbq">Was this report useful?</span>', width="content")
        st.feedback("thumbs", key=f"fb-{rid}", on_change=_send_feedback, args=(rid, f"fb-{rid}"))


# --- trust & governance panel ------------------------------------------------------------------------

def gov_panel(answer: dict | None, me: dict, catalog: dict) -> None:
    grains = {v["name"]: v.get("grain") or "" for v in catalog.get("views") or []}
    if answer and answer.get("views"):
        sources = "".join(theme.gov_source(v, grains.get(v, "")) for v in answer["views"])
    else:
        sources = '<div class="muted">The governed views a report reads appear here.</div>'
    internal = me.get("role") == "internal"
    visible, total = me.get("clients_visible"), me.get("clients_total")
    access = (theme.gov_line("Role", theme._e(role_text(me)))
              + theme.gov_line("Clients visible", f"{visible if visible is not None else '—'} / {total or '—'}")
              + theme.gov_line("PHI", "minimized · masked", "ok")
              + theme.gov_line("Row filter", "not needed · internal" if internal else "server-side ✓",
                               "" if internal else "ok"))
    sections = [theme.gov_section("Data sources", sources), theme.gov_section("Access scope", access),
                theme.gov_section("Validation", _validation(answer)),
                theme.gov_section("Confidence", theme.confidence_bar(
                    (answer or {}).get("confidence"), (answer or {}).get("confidence_reasons") or []))]
    hazards = _hazards(answer)
    st.html(theme.gov_panel("".join(sections) + hazards))
    ok = bool(answer and answer.get("status") == "ok")
    with st.container(key="gov-actions"):
        saved = bool(ok and answer.get("_report_id"))
        with st.popover("✓ Saved recipe" if saved else "＋ Save as recipe", key="act-save", width="stretch",
                        disabled=not (ok and answer.get("sql"))):
            if saved:
                st.html(f'<div class="who">Saved as <b>{theme._e(answer.get("_name") or title_of(answer))}</b>. Re-run '
                        "it from the rail, or schedule it from All reports.</div>")
            elif ok:
                name_key = f"save-name-{answer['request_id']}"
                st.text_input("Recipe name", value=title_of(answer, answer.get("_name"))[:120], key=name_key,
                              max_chars=120)
                st.button("Save recipe", key="act-save-go", type="primary", width="stretch",
                          on_click=_save_current, args=(name_key,))
        if st.button("◷ Schedule", key="act-sched", disabled=not (ok and answer.get("sql"))):
            schedule_dialog(None, answer)
        with st.popover("⇲ Export", key="act-exp", disabled=not ok, width="stretch"):
            if ok:
                slug = answer["request_id"][:8]
                st.download_button("Excel (.xlsx) with provenance", to_excel(answer), file_name=f"nsh-{slug}.xlsx",
                                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                   key="exp-xlsx", width="stretch")
                st.download_button("CSV", to_csv(answer.get("columns") or [], answer.get("rows") or []),
                                   file_name=f"nsh-{slug}.csv", mime="text/csv", key="exp-csv", width="stretch")
    st.html(theme.audit_note((answer or {}).get("request_id")))


def _validation(answer: dict | None) -> str:
    if not answer:
        return '<div class="muted">Checks appear with a report.</div>'
    checks = answer.get("checks") or []
    if not checks:
        return theme.gov_line("Query checks", "no validator ran", "warn")
    query = [c for c in checks if not c["rule_id"].startswith("RESULT")]
    result = [c for c in checks if c["rule_id"].startswith("RESULT")]
    passed = sum(c["status"] in ("passed", "applied") for c in query)
    blocked = any(c["status"] == "blocked" for c in checks)
    lines = theme.gov_line("Query checks", f"{passed}/{len(query)} passed",
                           "ok" if passed == len(query) else ("" if blocked else "warn"))
    if result:
        warnings = sum(c["status"] == "warning" for c in result)
        lines += theme.gov_line("Result checks", "passed" if not warnings else
                                f"{warnings} warning{'s' if warnings != 1 else ''}", "ok" if not warnings else "warn")
    if answer.get("attempts"):
        lines += theme.gov_line("Attempts", str(answer["attempts"]))
    source = "nsh_pipeline.guard" if any(c["rule_id"].startswith("GUARD") for c in checks) else "engine built-in"
    return lines + theme.gov_line("Validator", theme.code(source))


def _hazards(answer: dict | None) -> str:
    if not answer:
        return ""
    out = []
    if answer.get("status") == "refused":
        out.append(theme.hazard("<b>Blocked.</b> " + theme._e("; ".join(answer.get("reasons") or [])
                                                           or "The validator refused this query."), "crit"))
    notes = list(answer.get("notes") or [])
    if answer.get("suppressed_rows"):
        notes.append(f"{answer['suppressed_rows']} small-cell row(s) were hidden to protect privacy.")
    if notes:
        out.append(theme.hazard("<b>Data hazard.</b> " + " ".join(theme._e(n) for n in notes)))
    if answer.get("engine") == "golden":
        out.append(theme.hazard("<b>Stand-in engine.</b> Answers come from the golden SQL set (no LLM): only "
                                "questions in that set are answered, each still checked by the guard."))
    return "".join(out)


# --- schedule dialog ---------------------------------------------------------------------------------

@st.dialog("Schedule report")
def schedule_dialog(report: dict | None, answer: dict | None = None) -> None:
    """Deliver a saved report by email. From the governance panel the report on screen is saved first."""
    _schedule_form(report, answer)


def _schedule_form(report: dict | None, answer: dict | None = None) -> None:
    current = (report or {}).get("schedule") or {}
    name = report["name"] if report else title_of(answer or {}, (answer or {}).get("_name"))
    upcoming = _when((report or {}).get("next_run_at"))
    now = (f"<br><br>Now: {theme._e(_schedule_text(report))} · next run <b>{theme._e(upcoming)}</b>."
           if upcoming else "")
    st.html(f'<div class="who">Deliver <b>{theme._e(name)}</b> automatically: the saved SQL re-runs on the latest '
            f"data and the result is emailed as a table with an Excel attachment.{now}</div>")
    key = report["id"] if report else "current"
    with st.form(f"schedule-{key}", border=False):
        frequency = st.selectbox("Frequency", ["daily", "weekly", "monthly"],
                                 index=["daily", "weekly", "monthly"].index(current.get("frequency", "weekly")))
        weekday = st.selectbox("Weekday (weekly)", WEEKDAYS, index=current.get("weekday", 0))
        day = st.number_input("Day of month (monthly)", 1, 28, current.get("day", 1))
        hour = st.slider("Hour (UTC)", 0, 23, current.get("hour_utc", 7))
        recipients = st.text_input("Email to (comma-separated)", ", ".join(current.get("recipients") or []))
        saved = st.form_submit_button("Confirm schedule", type="primary")
        removed = st.form_submit_button("Remove schedule") if current else False
    if not (saved or removed):
        return
    schedule = None if removed else {"frequency": frequency, "weekday": WEEKDAYS.index(weekday), "day": int(day),
                                     "hour_utc": int(hour),
                                     "recipients": [r.strip() for r in recipients.split(",") if r.strip()]}
    client = get_client()
    try:
        report_id = report["id"] if report else (answer or {}).get("_report_id")
        if report_id is None and answer:
            report_id = client.save_report(name[:120], answer["question"], answer["sql"], answer.get("chart"))["id"]
            answer["_report_id"] = report_id
        client.schedule_report(report_id, schedule)
        _toast("Schedule removed" if removed else f"Schedule saved · {frequency} at {int(hour):02d}:00 UTC")
    except ApiError as error:
        _toast(f"Not saved: {error.detail}", ok=False)
    st.rerun()


# --- gallery and catalog -----------------------------------------------------------------------------

def gallery_view(templates: list[dict], reports: list[dict], domain: str | None) -> None:
    with st.container(key="card-gallery"):
        title = f"{domain_text(domain)} reports" if domain else "Saved reports & recipes"
        st.html(theme.section_head(title, "Click a card to run it — each report composes its own widget layout "
                                          "from the shape of its result."))
        with st.container(key="gal"):
            for i, template in enumerate(templates):
                if domain and (template.get("domain") or "other") != domain:
                    continue
                with st.container(key=f"gcard-{i}"):
                    st.html(theme.gcard(domain_text(template.get("domain")), template["name"], template["question"],
                                        ["report type", "▶ run"]))
                    st.button(f"Run {template['name']}", key=f"gal-{i}", on_click=_queue,
                              args=(template["question"], template["name"]))
        if domain:
            return
        st.html('<div class="eyebrow" style="margin-top:20px">Your saved recipes</div>')
        if not reports:
            st.html(theme.hint("Nothing saved yet. Run a report, then use “Save as recipe” in the governance panel."))
            return
        with st.container(key="galsaved"):
            for report in reports:
                with st.container(key=f"saved-{report['id']}"):
                    meta = [_schedule_text(report)]
                    if report.get("next_run_at"):
                        meta.append(f"next run {_when(report['next_run_at'])}")
                    if report.get("last_status"):
                        meta.append(f"last run {report['last_status']}")
                    st.html(theme.gcard("Saved recipe", report["name"], report["question"], meta))
                    with st.container(horizontal=True, key=f"savedacts-{report['id']}"):
                        st.button("▶ Run", key=f"run-{report['id']}", on_click=_queue,
                                  args=(report["question"], report["name"]), kwargs={"report_id": report["id"]})
                        if st.button("◷ Schedule", key=f"sched-{report['id']}"):
                            schedule_dialog(report)
                        st.button("Delete", key=f"del-{report['id']}", on_click=_delete_report,
                                  args=(report["id"],))


def catalog_view(catalog: dict, tab: str) -> None:
    with st.container(key="card-catalog"):
        st.html(theme.section_head(
            "Data awareness — semantic layer",
            "The contract the platform is grounded in: the warehouse's source tables, the governed views queries "
            "may read, the defined metrics and the business glossary. It is what keeps generated SQL correct and "
            "safe."))
        with st.container(horizontal=True, key="tabs"):
            for key, text in CATALOG_TABS:
                st.button(text, key=f"tab-{key}", on_click=_go, args=("catalog",), kwargs={"tab": key})
        if tab == "sources":
            body = "".join(theme.source_row(s) for s in catalog.get("sources") or [])
        elif tab == "metrics":
            body = "".join(theme.metric_row(m) for m in catalog.get("metrics") or [])
        elif tab == "glossary":
            query = st.text_input("Filter glossary terms", key="gsearch", placeholder="Filter glossary terms…",
                                  label_visibility="collapsed").strip().lower()
            terms = [t for t in catalog.get("glossary") or []
                     if not query or query in t["term"].lower() or query in (t.get("definition") or "").lower()]
            body = "".join(theme.term_row(t) for t in terms)
        else:
            body = "".join(theme.view_row(v) for v in catalog.get("views") or [])
        st.html(body or theme.hint("Nothing to show: the catalog is not available."))


# --- denial risk (internal users) --------------------------------------------------------------------

def risk_view() -> None:
    client = get_client()
    with st.container(key="card-risk"):
        st.html(theme.section_head("Swipe denial risk", "Score a card swipe with the Phase 2 production denial model. "
                                   "The form takes swipe features and nothing else, so a risk score is never shown "
                                   "next to a member's identity."))
        try:
            schema = client.predict_schema()
        except ApiError as error:
            st.html(theme.hazard(theme._e(error.detail)))
            return
        st.html(f'<div class="hint" style="margin:6px 0 12px">model <b>{theme._e(schema["model_version"])}</b> · '
                f'decision threshold <b>{schema["threshold"]:.3f}</b></div>')
        categorical = schema["categorical"]

        def choice(column, name, index=0):
            values = categorical.get(name) or []
            return column.selectbox(label(name).capitalize(), values, index=min(index, max(len(values) - 1, 0))) \
                if values else column.text_input(label(name).capitalize())

        with st.form("score", border=False):
            a, b, c = st.columns(3)
            swipe = {"amount_usd": a.number_input("Amount (USD)", 0.0, 50000.0, 120.0, step=10.0),
                     "plan_deductible": b.number_input("Plan deductible (USD)", 0.0, 20000.0, 1500.0, step=250.0),
                     "tenure_days": c.number_input("Tenure (days since hire)", 0, 20000, 400),
                     "prior_denials_90d": a.number_input("Denials in the previous 90 days", 0, 50, 0),
                     "service_month": b.number_input("Service month", 1, 12, 6),
                     "service_category": choice(c, "service_category"), "coverage_tier": choice(a, "coverage_tier"),
                     "carrier": choice(b, "carrier"), "age_band": choice(c, "age_band"),
                     "group_size_bucket": choice(a, "group_size_bucket"), "state": choice(b, "state")}
            swipe["is_debit_card"] = c.selectbox("Paid with the debit card", ["Yes", "No"]) == "Yes"
            scored = st.form_submit_button("Score swipe", type="primary")
        if scored:
            try:
                prediction = client.predict([swipe])["predictions"][0]
            except ApiError as error:
                st.html(theme.hazard(theme._e(error.detail)))
                return
            show_html(score_html(prediction["denial_probability"], schema["threshold"],
                               prediction["predicted_denied"]))
    with st.container(key="card-batch"):
        st.html(theme.section_head("Score a file", "A CSV with exactly these columns and no identifiers: "
                                   + theme._e(", ".join(schema["numeric"] + list(categorical))) + "."))
        upload = st.file_uploader("CSV of swipes", type=["csv"], label_visibility="collapsed")
        if upload is not None:
            _score_file(client, upload, schema)


def score_html(p: float, t: float, denied: bool) -> str:
    """KPI tiles and a bullet bar of the probability against the decision threshold."""
    verdict = "Likely denied" if denied else "Likely approved"
    tiles = w.kpis([("Denial probability", f"{p:.1%}", "at or above the threshold" if p >= t else "below the threshold",
                     "down" if p >= t else "up"), ("Decision", verdict, "", "flat"),
                    ("Threshold", f"{t:.1%}", "chosen on validation data", "flat")])
    bar = w.chart_box(w.hbars([("This swipe", p, f"{p:.1%}")], 1.0, title="Denial probability vs threshold",
                              sub="red at or above the threshold", ref=t, ref_label=f"threshold {t:.1%}",
                              colors=["var(--critical)" if p >= t else "var(--s1)"]))
    return tiles + w.rowgrid([(1.0, bar)])


def prepare_batch(frame: pd.DataFrame, schema: dict) -> tuple[pd.DataFrame | None, str | None]:
    """The uploaded swipes in /predict's columns, or why they can't be scored (identifiers are refused)."""
    expected = schema["numeric"] + list(schema["categorical"])
    extra, missing = sorted(set(frame.columns) - set(expected)), sorted(set(expected) - set(frame.columns))
    if extra or missing:
        return None, (("Remove these columns (identifiers or unknown fields are not accepted): " + ", ".join(extra)
                       + ". " if extra else "") + ("Missing columns: " + ", ".join(missing) + "." if missing else ""))
    batch = frame[expected].copy()
    batch["is_debit_card"] = batch["is_debit_card"].astype(str).str.lower().isin(["true", "1", "yes"])
    return batch, None


def score_batch(client: ApiClient, batch: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """The batch with denial_probability and predicted_denied appended, and the threshold used."""
    result = client.predict(batch.to_dict("records"))
    scores = pd.DataFrame(result["predictions"])
    return pd.concat([batch.reset_index(drop=True), scores], axis=1), result["threshold"]


def batch_html(scored: pd.DataFrame, threshold: float) -> str:
    tiles = w.kpis([("Swipes scored", f"{len(scored):,}", "", "flat"),
                    ("Likely denied", f"{scored['predicted_denied'].mean():.1%}", "of the file", "flat"),
                    ("Mean probability", f"{scored['denial_probability'].mean():.1%}", "", "flat")])
    hist = w.chart_box(w.histogram(scored["denial_probability"].tolist(), threshold,
                                   title="Denial probability across the file",
                                   sub=f"dashed = decision threshold {threshold:.1%}"))
    return tiles + w.rowgrid([(1.0, hist)])


def _score_file(client: ApiClient, upload, schema: dict) -> None:  # pragma: no cover - thin UI over the above
    batch, problem = prepare_batch(pd.read_csv(upload), schema)
    if problem:
        st.html(theme.hazard(theme._e(problem)))
        return
    try:
        scored, threshold = score_batch(client, batch)
    except ApiError as error:
        st.html(theme.hazard(theme._e(error.detail)))
        return
    show_html(batch_html(scored, threshold))
    out = io.StringIO()
    scored.to_csv(out, index=False)
    st.download_button("Download scored CSV", out.getvalue().encode("utf-8"), file_name="scored-swipes.csv",
                       mime="text/csv")


# --- shell -------------------------------------------------------------------------------------------

def footnote(health: dict) -> str:
    model = (health.get("denial_model") or {}).get("version") or "none yet"
    data = theme._e(health.get("data_version") or "unknown")
    as_of = f' as of {theme._e(health["data_as_of"])}' if health.get("data_as_of") else ""
    return (f'<p class="footnote">NSH Agentic Reporting Platform · data <b>{data}</b>{as_of}'
            + f' · engine <b>{theme._e(health.get("engine") or "unknown")}</b> · denial model <b>{theme._e(model)}</b>'
            " · every number is computed by SQL on the governed views.</p>")


def run() -> None:
    """The app shell: theme, identity, top bar, banner, rail | page | governance."""
    if "mode" not in st.session_state:
        st.session_state.mode = "dark" if st.query_params.get("theme") == "dark" else "light"
    view = _state("view", "ask")
    _state("rank", "value")
    _state("tab", "views")
    client = get_client()
    try:
        me = _cached("me", client.whoami)
        health = _cached("health", client.health)
    except ApiError as error:
        st.html(theme.css(st.session_state.mode))
        with st.container(key="shell"), st.container(key="card-denied"):
            st.html(theme.status_card("Access denied", [error.detail]))
        return
    if view == "risk" and not me.get("can_predict"):
        view = st.session_state.view = "ask"
    catalog = _catalog(client)
    templates = _templates(client)
    try:
        reports = client.reports()
    except ApiError:
        reports = []
    st.html(theme.css(st.session_state.mode))
    topbar(me)
    with st.container(key="banner"):
        st.html(theme.banner(BANNER))
    with st.container(key="shell"):
        left, centre, right = st.columns([236, 900, 300], vertical_alignment="top")
        with centre, st.container(key="main"):  # first: a queued question runs here and joins the rail's Recent
            if view == "gallery":
                gallery_view(templates, reports, st.session_state.get("domain"))
            elif view == "catalog":
                catalog_view(catalog, st.session_state.get("tab", "views"))
            elif view == "risk":
                risk_view()
            else:
                ask_view(me, templates)
        with left, st.container(key="rail"):
            rail(me, catalog, reports)
        with right, st.container(key="gov"):
            gov_panel(st.session_state.get("answer") if view == "ask" else None, me, catalog)
    st.html(theme.active_css(active_keys(view)))
    st.html(footnote(health))
