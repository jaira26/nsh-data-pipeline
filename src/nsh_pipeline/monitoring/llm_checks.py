"""The four LLM monitoring checks behind reports/monitoring/<period>/decision.json.

data_drift      the month's rows of each monitored view (params monitoring.llm.data_drift.columns) against the
                training window (monitoring/reference.py, decision 131) and, as a secondary signal, against the
                reference_months before it: KS for numeric columns, chi-square for categorical ones; a column
                drifted when p < p_value; retrain when share_drifted > max_share_drifted vs the training window
schema_drift    the connection's governed views (DESCRIBE) against the semantic layer: missing / added columns,
                type changes, missing views (decision 127)
question_drift  the month's questions classified to a domain by matching the semantic layer's vocabulary (view and
                column names, metric names, glossary terms and synonyms); JS distance between that domain mix and
                the golden questions' mix, and the share that matches nothing ("uncovered") (decision 128)
accuracy        execution and plan accuracy of the model on the golden split, current connection vs baseline
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

import pandas as pd

from nsh_pipeline.monitoring import stats

UNCOVERED = "uncovered"
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "by", "did", "do", "does", "each", "for", "from", "had", "has", "have", "how",
    "in", "is", "it", "last", "list", "many", "me", "most", "much", "of", "on", "or", "per", "show", "that", "the",
    "their", "there", "this", "to", "top", "was", "were", "what", "when", "which", "who", "with", "view", "qs", "id",
    "total", "number", "count", "average", "avg", "sum", "share", "rate", "month", "monthly", "year", "date", "day",
    "trend", "changed", "recorded", "all", "by", "between", "over", "than", "more", "less", "new", "flag", "usd",
}


# ---- data drift -----------------------------------------------------------------------------------------------------
def window_frame(con, view: str, time_column: str, columns: list[str], start, end) -> pd.DataFrame:
    """``columns`` of ``view`` for rows whose time column is in [start, end] (start None = from the beginning)."""
    select = ", ".join(f'"{c}"' for c in columns)
    where = f"CAST(\"{time_column}\" AS DATE) <= DATE '{end}'"
    if start is not None:
        where += f" AND CAST(\"{time_column}\" AS DATE) >= DATE '{start}'"
    return con.execute(f'SELECT {select} FROM "{view}" WHERE {where}').df()


def month_frames(con, view: str, time_column: str, columns: list[str], period: str,
                 reference_months: int) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """(rolling reference rows, current rows, reference periods): the month vs the ``reference_months`` before it."""
    current = pd.Period(period, freq="M")
    first = current - int(reference_months)
    reference = window_frame(con, view, time_column, columns, first.start_time.date(),
                             (current - 1).end_time.date())
    month = window_frame(con, view, time_column, columns, current.start_time.date(), current.end_time.date())
    return reference, month, [str(first + i) for i in range(int(reference_months))]


def column_tests(reference: pd.DataFrame, current: pd.DataFrame, numeric: list[str], categorical: list[str],
                 p_value: float, prefix: str = "") -> dict:
    """{prefix+column: {test, statistic, p_value, drifted}} from scipy."""
    out = {}
    for column in numeric:
        result = stats.ks(reference[column], current[column])
        out[prefix + column] = {"test": "ks", **result,
                                "drifted": result["p_value"] is not None and result["p_value"] < p_value}
    for column in categorical:
        result = stats.chi2(reference[column], current[column])
        out[prefix + column] = {"test": "chi2", **result,
                                "drifted": result["p_value"] is not None and result["p_value"] < p_value}
    return out


def summarize_drift(tests: dict, max_share: float) -> dict:
    judged = {k: v for k, v in tests.items() if v["p_value"] is not None}
    drifted = sorted(k for k, v in judged.items() if v["drifted"])
    share = round(len(drifted) / len(judged), 4) if judged else None
    return {"share_drifted": share, "drifted_columns": drifted, "n_columns": len(judged),
            "drifted": share is not None and share > max_share}


# ---- schema drift ---------------------------------------------------------------------------------------------------
def observed_schema(con) -> dict[str, list[tuple[str, str]]]:
    """{view: [(column, type), ...]} for every view/table in the connection's main schema."""
    names = [r[0] for r in con.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main' "
        "AND table_catalog = current_database() ORDER BY table_name").fetchall()]
    return {name: [(r[0], r[1]) for r in con.execute(f'DESCRIBE main."{name}"').fetchall()] for name in names}


def schema_drift(con, layer) -> dict:
    observed = observed_schema(con)
    missing, added, type_changes, missing_views = [], [], [], []
    for view in layer.views():
        expected = {c.name: c.type for c in layer.columns(view)}
        if view not in observed:
            missing_views.append(view)
            missing += [f"{view}.{c}" for c in expected]
            continue
        actual = dict(observed[view])
        missing += [f"{view}.{c}" for c in expected if c not in actual]
        added += [f"{view}.{c}" for c in actual if c not in expected]
        type_changes += [{"column": f"{view}.{c}", "expected": t, "actual": actual[c]}
                         for c, t in expected.items() if c in actual and actual[c] != t]
    return {"drifted": bool(missing or added or type_changes), "missing_columns": missing, "added_columns": added,
            "type_changes": type_changes, "missing_views": missing_views}


# ---- question drift -------------------------------------------------------------------------------------------------
def _tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z]+", str(text).lower().replace("_", " "))
    return {w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            for w in words if w not in STOPWORDS and len(w) > 1}


class DomainMatcher:
    """Assigns a question to the domain whose semantic-layer vocabulary it matches best, or "uncovered"."""

    def __init__(self, layer):
        self.words: dict[str, Counter] = defaultdict(Counter)
        self.phrases: list[tuple[str, str]] = []
        for name in layer.views():
            view = layer.view(name)
            vocabulary = _tokens(name)
            for column in view.columns:
                vocabulary |= _tokens(column.name) | _tokens(column.label or "")
            for metric in view.metrics:
                vocabulary |= _tokens(metric.name) | _tokens(metric.label)
            self.words[view.domain].update(vocabulary)
        for term in layer.glossary():
            view_name = term.maps_to.split(".")[0].split()[0]
            if view_name in layer.views():
                domain = layer.view(view_name).domain
                for phrase in (term.term, *term.synonyms):
                    self.phrases.append((" ".join(sorted(_tokens(phrase))), domain))
                    self.words[domain].update(_tokens(phrase))

    def domain(self, question: str) -> str:
        tokens = _tokens(question)
        scores: Counter = Counter()
        for domain, vocabulary in self.words.items():
            scores[domain] = sum(1 for t in tokens if t in vocabulary)
        for phrase, domain in self.phrases:
            if phrase and set(phrase.split()) <= tokens:
                scores[domain] += 2
        if not scores or max(scores.values()) == 0:
            return UNCOVERED
        best = max(scores.values())
        return sorted(d for d, s in scores.items() if s == best)[0]


def question_drift(month: list[str], reference: list[str], matcher: DomainMatcher, *, max_js: float,
                   max_uncovered: float) -> dict:
    month_domains = [matcher.domain(q) for q in month]
    mix, reference_mix = stats.distribution(month_domains), stats.distribution(matcher.domain(q) for q in reference)
    js = stats.js_distance(mix, reference_mix)
    uncovered = round(month_domains.count(UNCOVERED) / len(month_domains), 4) if month_domains else None
    return {"drifted": (js is not None and js > max_js) or (uncovered is not None and uncovered > max_uncovered),
            "js_distance": js, "uncovered_share": uncovered, "domain_mix": mix, "reference_mix": reference_mix,
            "n_questions": len(month)}
