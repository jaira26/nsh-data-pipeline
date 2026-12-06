"""Drift scenarios (params.yaml -> stream.scenarios) applied to one month, so every decision path can be rehearsed
offline on the real warehouse without changing it.

    baseline         the month as delivered
    data_shift       amount_usd x amount_multiplier on the month's swipes, and category_shift {category: points}
                     moves that share of the month's swipes (seeded) into the category      -> data drift
    schema_change    rename {view.column: new_name} and drop [view.column] in a scenario connection: an in-memory
                     DuckDB that attaches the warehouse read-only and re-creates the governed views on top of it
                                                                                             -> schema drift, and
                     accuracy decay because golden SQL on the renamed/dropped columns now fails
    question_drift   ``share`` of the month's questions replaced by questions about ``domains`` that are not in
                     the semantic layer                                                      -> question drift
(late_labels and concept_drift are denial-model scenarios, used by monitoring.denial.)
"""
from __future__ import annotations

import random
import zlib

import numpy as np
import pandas as pd

AMOUNT_COLUMN = "amount_usd"
CATEGORY_COLUMN = "service_category"
DATA_SHIFT_VIEW = "swipes_view"


def scenario_settings(params: dict, name: str) -> dict:
    scenarios = (params.get("stream") or {}).get("scenarios") or {}
    if name not in scenarios:
        raise ValueError(f"unknown scenario {name!r}; expected one of {list(scenarios)}")
    return dict(scenarios[name] or {})


def period_seed(seed: int, period: str, salt: str = "") -> int:
    """A stable per-month seed (same params + month -> same scenario)."""
    return (int(seed) + zlib.crc32(f"{period}|{salt}".encode())) % (2 ** 31)


# ---- data_shift -----------------------------------------------------------------------------------------------------
def shift_frame(frame: pd.DataFrame, settings: dict, seed: int) -> pd.DataFrame:
    """The month's rows with the data_shift applied (a copy; columns that are absent are left alone)."""
    out = frame.copy()
    multiplier = settings.get("amount_multiplier")
    if multiplier is not None and AMOUNT_COLUMN in out:
        out[AMOUNT_COLUMN] = out[AMOUNT_COLUMN].astype(float) * float(multiplier)
    shifts = settings.get("category_shift") or {}
    if shifts and CATEGORY_COLUMN in out and len(out):
        rng = np.random.default_rng(seed)
        for category, points in shifts.items():
            others = np.flatnonzero((out[CATEGORY_COLUMN] != category).to_numpy())
            count = min(len(others), int(round(float(points) * len(out))))
            if count:
                chosen = rng.choice(others, size=count, replace=False)
                out.iloc[chosen, out.columns.get_loc(CATEGORY_COLUMN)] = category
    return out


# ---- schema_change --------------------------------------------------------------------------------------------------
def _split(qualified: str) -> tuple[str, str]:
    view, _, column = str(qualified).partition(".")
    if not column:
        raise ValueError(f"schema_change entries are view.column, got {qualified!r}")
    return view, column


def scenario_connection(warehouse_path, settings: dict):
    """(connection, changes). Without rename/drop: the read-only warehouse itself. With them: an in-memory DuckDB
    whose main schema re-creates every governed view of the attached (read-only) warehouse with the changes."""
    import duckdb

    from nsh_pipeline.semantic.warehouse import connect

    rename = {_split(k): v for k, v in (settings.get("rename") or {}).items()}
    drop = {_split(k) for k in settings.get("drop") or []}
    if not rename and not drop:
        return connect(warehouse_path), []
    con = duckdb.connect(":memory:")
    escaped = str(warehouse_path).replace("'", "''")
    con.execute(f"ATTACH '{escaped}' AS wh (READ_ONLY)")
    views = [r[0] for r in con.execute("SELECT table_name FROM information_schema.tables WHERE table_catalog = 'wh' "
                                       "AND table_schema = 'main' ORDER BY table_name").fetchall()]
    changes = []
    for view in views:
        columns = [r[0] for r in con.execute(f'DESCRIBE wh.main."{view}"').fetchall()]
        select = []
        for column in columns:
            if (view, column) in drop:
                changes.append(f"dropped {view}.{column}")
                continue
            new = rename.get((view, column))
            if new:
                changes.append(f"renamed {view}.{column} -> {new}")
                select.append(f'"{column}" AS "{new}"')
            else:
                select.append(f'"{column}"')
        con.execute(f'CREATE VIEW main."{view}" AS SELECT {", ".join(select)} FROM wh.main."{view}"')
    return con, changes


# ---- question_drift -------------------------------------------------------------------------------------------------
def drift_question(domain: str, period: str, index: int) -> str:
    """A synthetic question about a domain the semantic layer does not cover (no real wording, decision 129)."""
    words = domain.replace("_", " ")
    shapes = ("How many {d} were recorded in {p}?", "Show the {d} trend for {p}.",
              "Which {d} changed most in {p}?", "List the top {d} for {p}.")
    return shapes[index % len(shapes)].format(d=words, p=period)


def _allocate(sizes: dict[str, int], sample_size: int) -> dict[str, int]:
    """Proportional allocation of ``sample_size`` over the groups, largest remainder first (ties by name)."""
    total = sum(sizes.values())
    quotas = {g: sample_size * n / total for g, n in sizes.items()}
    counts = {g: int(q) for g, q in quotas.items()}
    for g in sorted(sizes, key=lambda g: (counts[g] - quotas[g], g))[: sample_size - sum(counts.values())]:
        counts[g] += 1
    return counts


def month_questions(questions: list[str], period: str, *, sample_size: int, seed: int,
                    settings: dict | None = None, domains: list[str] | None = None) -> list[str]:
    """The month's question log: a seeded sample of known questions, with the question_drift share replaced.

    With ``domains`` (each question's labelled domain) the sample is representative, as a quiet month should be:
    each domain gets its share of ``sample_size`` (largest remainder), drawn without repeats within the domain.
    Without it, a plain draw with replacement, whose domain mix can stray from the question set's by chance
    (decision 155)."""
    rng = random.Random(period_seed(seed, period, "questions"))
    if domains is not None and questions:
        if len(domains) != len(questions):
            raise ValueError("domains must give one domain per question")
        groups: dict[str, list[str]] = {}
        for question, domain in sorted(zip(questions, domains)):
            groups.setdefault(str(domain), []).append(question)
        sample = []
        for domain, count in sorted(_allocate({d: len(g) for d, g in groups.items()}, sample_size).items()):
            pool = groups[domain]
            sample += (rng.sample(pool, count) if count <= len(pool)
                       else [pool[rng.randrange(len(pool))] for _ in range(count)])
        rng.shuffle(sample)
    else:
        pool = sorted(questions)
        sample = [pool[rng.randrange(len(pool))] for _ in range(sample_size)] if pool else []
    settings = settings or {}
    domains, share = list(settings.get("domains") or []), float(settings.get("share") or 0.0)
    if domains and share > 0 and sample:
        count = int(round(share * len(sample)))
        for i, position in enumerate(sorted(rng.sample(range(len(sample)), count))):
            sample[position] = drift_question(domains[i % len(domains)], period, i)
    return sample
