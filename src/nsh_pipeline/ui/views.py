"""The app's pages: Ask, Reports and (internal users) Denial risk. Entry point: ui/app.py.

Everything goes through the Ask API (client.py); the app never touches the database or a model itself.
An answer is rendered as a "report card": the question, a headline written from the numbers, a chart or
KPI tiles, the table and SQL, downloads, save-as-report, thumbs, and the provenance strip.
"""
from __future__ import annotations

import io
import os

import pandas as pd
import streamlit as st

from nsh_pipeline.api.presentation import fmt, is_number, label, unit
from nsh_pipeline.ui import theme
from nsh_pipeline.ui.charts import SERIES, build_chart, probability_histogram
from nsh_pipeline.ui.client import IAP_HEADER, ApiClient, ApiError, start_local_api
from nsh_pipeline.ui.export import to_csv, to_excel

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
EXAMPLES_SHOWN = 6


# --- connection --------------------------------------------------------------------------------------

@st.cache_resource(show_spinner="Starting the local Ask API…")
def _local_api(params_path: str) -> str:  # pragma: no cover - starts a server
    from nsh_pipeline.config import load_params

    return start_local_api(load_params(params_path))


def get_client() -> ApiClient:
    """The session's API client: ARP_API_URL on Cloud Run, else an API started in this process."""
    if "api_client" not in st.session_state:  # pragma: no cover - tests inject their own client
        url = os.environ.get("ARP_API_URL") or _local_api(os.environ.get("ARP_PARAMS", "params.yaml"))
        st.session_state.api_client = ApiClient(url, identity=st.context.headers.get(IAP_HEADER))
    return st.session_state.api_client


def _templates(client: ApiClient) -> list[dict]:
    """The report types (fetched once per session)."""
    if not st.session_state.get("templates"):
        st.session_state.templates = client.templates()
    return st.session_state.templates


def _state(key: str, default):
    if key not in st.session_state:
        st.session_state[key] = default
    return st.session_state[key]


# --- the answer card ---------------------------------------------------------------------------------

def _table_config(df: pd.DataFrame) -> dict:
    config = {}
    for column in df.columns:
        values = [v for v in df[column].tolist() if is_number(v)]
        if not values or len(values) < len(df[column].dropna()):
            config[column] = st.column_config.TextColumn(label(column))
            continue
        kind = unit(column, values)
        number_format = {"rate": "percent", "money": "dollar"}.get(kind, "localized")
        config[column] = st.column_config.NumberColumn(label(column), format=number_format)
    return config


def _send_feedback(request_id: str, key: str) -> None:
    rating = st.session_state.get(key)
    if rating is None:
        return
    try:
        get_client().feedback(request_id, "up" if rating == 1 else "down")
        st.toast("Thanks: feedback recorded.", icon=":material/check:")
    except ApiError as error:
        st.toast(f"Feedback not recorded: {error.detail}", icon=":material/error:")


def _save_report(answer: dict, name_key: str) -> None:
    name = (st.session_state.get(name_key) or "").strip() or answer["question"][:80]
    try:
        get_client().save_report(name, answer["question"], answer["sql"], answer.get("chart"))
        st.toast(f"Saved “{name}” to your reports.", icon=":material/bookmark_added:")
    except ApiError as error:
        st.toast(f"Not saved: {error.detail}", icon=":material/error:")


def render_answer(answer: dict, key: str, *, allow_save: bool = True) -> None:
    """One answer as a report card (any status)."""
    status = answer.get("status")
    with st.container(key=f"answer-{key}"):
        st.html(theme.question_line(answer.get("question", ""), status, answer.get("cached", False)))
        if status == "ok":
            _render_result(answer, key, allow_save)
        elif status == "clarify":
            st.html(theme.headline(answer.get("clarification") or "Could you say a little more?"))
            _render_clarify_reply(answer, key)
        elif status == "refused":
            st.html(theme.headline("This question can't be answered here."))
            for reason in answer.get("reasons") or []:
                st.html(theme.note(f"— {reason}"))
        else:
            st.html(theme.headline("Something went wrong answering this."))
            st.html(theme.note(answer.get("error") or "Unknown error."))
        st.html(theme.provenance(answer))


def _render_result(answer: dict, key: str, allow_save: bool) -> None:
    columns, rows, chart = answer.get("columns") or [], answer.get("rows") or [], answer.get("chart") or {}
    if answer.get("summary"):
        st.html(theme.headline(answer["summary"]))
    df = pd.DataFrame(rows, columns=columns)
    if chart.get("type") == "metric" and rows:
        context = ", ".join(fmt(c, rows[0][columns.index(c)]) for c in columns if c not in chart["y"])
        st.html(theme.kpis([(label(c), fmt(c, rows[0][columns.index(c)])) for c in chart["y"]], context or None))
        with st.expander("SQL", icon=":material/code:"):
            st.code(answer.get("sql") or "", language="sql")
    else:
        figure = build_chart(chart, columns, rows)
        tabs = st.tabs(["Chart", "Table", "SQL"] if figure is not None else ["Table", "SQL"])
        if figure is not None:
            with tabs[0]:
                st.altair_chart(figure, width="stretch")
        with tabs[-2]:
            st.dataframe(df, hide_index=True, width="stretch", column_config=_table_config(df))
        with tabs[-1]:
            st.code(answer.get("sql") or "", language="sql")
    if answer.get("truncated"):
        st.caption(f"Showing {len(rows):,} of {answer['row_count']:,} rows. The downloads contain the rows shown.")
    actions = st.columns([1.1, 1.1, 1.4, 2.4], vertical_alignment="center")
    actions[0].download_button("CSV", to_csv(columns, rows), file_name=f"nsh-{key[:8]}.csv", mime="text/csv",
                               icon=":material/download:", key=f"csv-{key}", width="stretch")
    actions[1].download_button("Excel", to_excel(answer), file_name=f"nsh-{key[:8]}.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                               icon=":material/table_view:", key=f"xlsx-{key}", width="stretch")
    if allow_save and answer.get("sql"):
        with actions[2].popover("Save report", icon=":material/bookmark_add:", width="stretch"):
            name_key = f"name-{key}"
            st.text_input("Report name", value=answer.get("_name") or answer["question"][:80], key=name_key)
            st.button("Save", key=f"save-{key}", type="primary", on_click=_save_report, args=(answer, name_key))
    with actions[3]:
        st.feedback("thumbs", key=f"fb-{key}", on_change=_send_feedback, args=(answer["request_id"], f"fb-{key}"))


def _render_clarify_reply(answer: dict, key: str) -> None:
    with st.form(f"clarify-{key}", border=False):
        reply = st.text_input("Your reply", placeholder="e.g. by denial rate", label_visibility="collapsed")
        if st.form_submit_button("Reply", icon=":material/reply:") and reply.strip():
            history = [{"role": "user", "content": answer["question"]},
                       {"role": "assistant", "content": answer.get("clarification") or ""}]
            _ask(reply.strip(), history)
            st.rerun()


# --- pages -------------------------------------------------------------------------------------------

def _ask(question: str, history: list[dict] | None = None, name: str | None = None) -> None:
    with st.spinner("Writing the SQL and running it on the warehouse…"):
        try:
            answer = get_client().ask(question, history)
        except ApiError as error:
            answer = {"request_id": f"error-{len(st.session_state.answers)}", "question": question,
                      "status": "failed", "error": error.detail, "latency_ms": 0}
    st.session_state.answers.insert(0, {**answer, "_name": name} if name else answer)


def _queue_example() -> None:
    choice = st.session_state.get("example")
    if choice:
        st.session_state.pending_question = (st.session_state.example_questions[choice], choice)
    st.session_state.example = None


def ask_page() -> None:
    _state("answers", [])
    client = get_client()
    st.html(theme.masthead("Nonstop Health · Agentic Reporting", "Ask the book of business",
                           "Ask in plain English. Each question becomes SQL on the governed warehouse views; "
                           "every number on this page is computed by the database, never written by the model."))
    with st.form("ask", clear_on_submit=True, border=False):
        cols = st.columns([5, 1.25], vertical_alignment="bottom")
        question = cols[0].text_input("Question", placeholder="e.g. What is the swipe denial rate for each "
                                      "service category?", label_visibility="collapsed")
        submitted = cols[1].form_submit_button("Ask", type="primary", icon=":material/arrow_forward:", width="stretch")
    templates = _templates(client)
    st.session_state.example_questions = {t["name"]: t["question"] for t in templates[:EXAMPLES_SHOWN]}
    st.pills("Try one", list(st.session_state.example_questions), key="example", on_change=_queue_example,
             label_visibility="collapsed")
    pending = st.session_state.pop("pending_question", None)
    if submitted and question.strip():
        _ask(question.strip())
    elif pending:
        _ask(pending[0], name=pending[1])
    if not st.session_state.answers:
        st.html(theme.note("Pick a report above or type a question. Answers appear here, newest first."))
    for answer in st.session_state.answers:
        render_answer(answer, answer["request_id"])


def _schedule_text(report: dict) -> str:
    schedule = report.get("schedule")
    if not schedule:
        return "Not scheduled"
    when = {"daily": "Every day", "weekly": f"Every {WEEKDAYS[schedule.get('weekday', 0)]}",
            "monthly": f"Monthly on day {schedule.get('day', 1)}"}[schedule["frequency"]]
    to = ", ".join(schedule.get("recipients") or []) or "no recipients"
    return f"{when} at {schedule.get('hour_utc', 7):02d}:00 UTC → {to}"


def _schedule_form(report: dict) -> None:
    current = report.get("schedule") or {}
    with st.form(f"schedule-{report['id']}", border=False):
        frequency = st.selectbox("Frequency", ["daily", "weekly", "monthly"],
                                 index=["daily", "weekly", "monthly"].index(current.get("frequency", "weekly")))
        weekday = st.selectbox("Weekday (weekly)", WEEKDAYS, index=current.get("weekday", 0))
        day = st.number_input("Day of month (monthly)", 1, 28, current.get("day", 1))
        hour = st.slider("Hour (UTC)", 0, 23, current.get("hour_utc", 7))
        recipients = st.text_input("Email to (comma-separated)", ", ".join(current.get("recipients") or []))
        saved = st.form_submit_button("Save schedule", type="primary")
        removed = st.form_submit_button("Remove schedule") if current else False
    if saved or removed:
        schedule = None if removed else {"frequency": frequency, "weekday": WEEKDAYS.index(weekday), "day": int(day),
                                         "hour_utc": int(hour), "recipients": [r.strip() for r in recipients.split(",")
                                                                               if r.strip()]}
        try:
            get_client().schedule_report(report["id"], schedule)
            st.toast("Schedule removed." if removed else "Schedule saved.", icon=":material/schedule:")
        except ApiError as error:
            st.toast(f"Not saved: {error.detail}", icon=":material/error:")
        st.rerun()


def reports_page() -> None:
    client = get_client()
    st.html(theme.masthead("Report library", "Reports",
                           "Start from a report type, or re-run and schedule the ones you saved. A saved report keeps "
                           "its SQL, so every re-run computes the same query on the latest data."))
    result = st.session_state.get("report_result")
    if result:
        render_answer(result, f"r-{result['request_id']}", allow_save=result.get("_from_template", False))
        st.html('<div class="nsh-rule"></div>')

    st.subheader("Report types")
    templates = _templates(client)
    for start in range(0, len(templates), 3):
        for col, (i, template) in zip(st.columns(3), enumerate(templates[start:start + 3], start=start)):
            with col.container(border=True, key=f"tpl-{i}", height="stretch"):
                st.html(f'<div class="nsh-eyebrow">{template.get("domain") or "report"}</div>'
                        f'<div class="nsh-side-name" style="margin:.35rem 0 .3rem">{template["name"]}</div>')
                st.caption(template["question"])
                if st.button("Run", key=f"run-tpl-{i}", icon=":material/play_arrow:"):
                    with st.spinner(f"Running {template['name']}…"):
                        st.session_state.report_result = {**client.ask(template["question"]), "_from_template": True,
                                                          "_name": template["name"]}
                    st.rerun()

    st.subheader("Your saved reports")
    reports = client.reports()
    if not reports:
        st.html(theme.note("Nothing saved yet. Run a report type or ask a question, then use “Save report”."))
    for report in reports:
        with st.container(border=True, key=f"saved-{report['id']}"):
            top = st.columns([4.2, 1, 1.5, 1.15], vertical_alignment="center")
            top[0].html(f'<div class="nsh-side-name">{report["name"]}</div>'
                        f'<div class="nsh-side-meta">{_schedule_text(report)}'
                        + (f' · next {report["next_run_at"][:16].replace("T", " ")} UTC' if report.get("next_run_at")
                           else "")
                        + (f' · last run {report["last_status"]}' if report.get("last_status") else "") + "</div>")
            if top[1].button("Run", key=f"run-{report['id']}", icon=":material/play_arrow:", width="stretch"):
                with st.spinner(f"Re-running {report['name']}…"):
                    st.session_state.report_result = client.run_report(report["id"])
                st.rerun()
            with top[2].popover("Schedule", icon=":material/schedule:", width="stretch"):
                _schedule_form(report)
            if top[3].button("Delete", key=f"del-{report['id']}", icon=":material/delete:", width="stretch"):
                client.delete_report(report["id"])
                st.rerun()
            st.caption(report["question"])


def _score_color(probability: float, threshold: float) -> str:
    return SERIES[1] if probability >= threshold else SERIES[0]


def risk_page() -> None:
    client = get_client()
    st.html(theme.masthead("Phase 2 model · internal only", "Swipe denial risk",
                           "Score a card swipe with the production denial model. The form takes swipe features and "
                           "nothing else, so a risk score is never shown next to a member's identity."))
    try:
        schema = client.predict_schema()
    except ApiError as error:
        st.html(theme.note(error.detail))
        return
    st.html(f'<div class="nsh-side-meta">model <b>{schema["model_version"]}</b> · decision threshold '
            f'<b>{schema["threshold"]:.3f}</b></div>')
    categorical = schema["categorical"]

    def choice(column, name, index=0):
        values = categorical.get(name) or []
        return column.selectbox(label(name).capitalize(), values, index=min(index, max(len(values) - 1, 0))) \
            if values else column.text_input(label(name).capitalize())

    with st.form("score", border=True):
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
        scored = st.form_submit_button("Score swipe", type="primary", icon=":material/insights:")
    if scored:
        try:
            prediction = client.predict([swipe])["predictions"][0]
        except ApiError as error:
            st.html(theme.note(error.detail))
            return
        p, t = prediction["denial_probability"], schema["threshold"]
        verdict = "Likely denied" if prediction["predicted_denied"] else "Likely approved"
        st.html(theme.kpis([("Denial probability", f"{p:.1%}"), ("Decision", verdict),
                            ("Threshold", f"{t:.1%}")]) + theme.meter(p, t, _score_color(p, t)))

    st.subheader("Score a file")
    st.caption("A CSV with exactly these columns and no identifiers: " + ", ".join(
        schema["numeric"] + list(categorical)) + ".")
    upload = st.file_uploader("CSV of swipes", type=["csv"], label_visibility="collapsed")
    if upload is not None:
        _score_file(client, upload, schema)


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


def _score_file(client: ApiClient, upload, schema: dict) -> None:  # pragma: no cover - thin UI over the two above
    batch, problem = prepare_batch(pd.read_csv(upload), schema)
    if problem:
        st.html(theme.note(problem))
        return
    try:
        scored, threshold = score_batch(client, batch)
    except ApiError as error:
        st.html(theme.note(error.detail))
        return
    st.html(theme.kpis([("Swipes scored", f"{len(scored):,}"),
                        ("Likely denied", f"{scored['predicted_denied'].mean():.1%}"),
                        ("Mean probability", f"{scored['denial_probability'].mean():.1%}")]))
    st.altair_chart(probability_histogram(scored["denial_probability"].tolist(), threshold), width="stretch")
    out = io.StringIO()
    scored.to_csv(out, index=False)
    st.download_button("Download scored CSV", out.getvalue().encode("utf-8"), file_name="scored-swipes.csv",
                       mime="text/csv", icon=":material/download:")


# --- shell -------------------------------------------------------------------------------------------

def sidebar(me: dict, health: dict) -> None:
    with st.sidebar:
        st.html(f'<div class="nsh-eyebrow">Signed in</div><div class="nsh-side-name">{me["user_id"]}</div>'
                f'<div class="nsh-side-meta">role <b>{me["role"]}</b>'
                + (f' · clients {", ".join(me["client_ids"])}' if me.get("client_ids") else "") + "</div>")
        model = health.get("denial_model") or {}
        st.html('<div class="nsh-rule" style="margin:.9rem 0"></div><div class="nsh-eyebrow">Platform</div>'
                f'<div class="nsh-side-meta">data <b>{health.get("data_version") or "unknown"}</b><br>'
                f'engine <b>{health.get("engine")}</b><br>'
                f'denial model <b>{model.get("version") or "none yet"}</b></div>')


def run() -> None:
    """The app shell: theme, identity, navigation."""
    st.html(theme.CSS)
    client = get_client()
    try:
        me = st.session_state.get("me") or st.session_state.setdefault("me", client.whoami())
        health = client.health()
    except ApiError as error:
        st.html(theme.masthead("Nonstop Health · Agentic Reporting", "Access denied", error.detail))
        return
    pages = [st.Page(ask_page, title="Ask", icon=":material/forum:", default=True),
             st.Page(reports_page, title="Reports", icon=":material/description:", url_path="reports")]
    if me.get("can_predict"):
        pages.append(st.Page(risk_page, title="Denial risk", icon=":material/monitoring:", url_path="risk"))
    navigation = st.navigation(pages)
    sidebar(me, health)
    navigation.run()
