"""Drift statistics (scipy / numpy) behind every retrain decision. Evidently only draws the report.

    ks(reference, current)           two-sample Kolmogorov-Smirnov on a numeric column -> {statistic, p_value}
    chi2(reference, current)         chi-square test of the category counts            -> {statistic, p_value}
    psi(reference, current, bins)    population stability index on reference-quantile bins
    js_distance(p, q)                Jensen-Shannon distance between two distributions (base 2, 0..1)
    distribution(values)             {category: share}
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon

EPS = 1e-6


def _clean(values) -> pd.Series:
    return pd.Series(values).dropna()


def ks(reference, current) -> dict:
    ref, cur = _clean(reference).astype(float), _clean(current).astype(float)
    if ref.empty or cur.empty:
        return {"statistic": None, "p_value": None}
    result = stats.ks_2samp(ref, cur)
    return {"statistic": round(float(result.statistic), 6), "p_value": float(result.pvalue)}


def chi2(reference, current) -> dict:
    """Chi-square test of homogeneity on the category counts (missing values are a category of their own)."""
    ref = pd.Series(reference).astype("object").where(pd.notna(reference), "<null>").astype(str)
    cur = pd.Series(current).astype("object").where(pd.notna(current), "<null>").astype(str)
    if ref.empty or cur.empty:
        return {"statistic": None, "p_value": None}
    categories = sorted(set(ref) | set(cur))
    if len(categories) < 2:
        return {"statistic": 0.0, "p_value": 1.0}
    table = np.array([[int((ref == c).sum()) for c in categories], [int((cur == c).sum()) for c in categories]])
    statistic, p_value, _, _ = stats.chi2_contingency(table)
    return {"statistic": round(float(statistic), 6), "p_value": float(p_value)}


def psi(reference, current, bins: int = 10) -> float | None:
    """PSI with bins at the reference quantiles (ties merged); empty bins get a small floor."""
    ref, cur = _clean(reference).astype(float).to_numpy(), _clean(current).astype(float).to_numpy()
    if ref.size == 0 or cur.size == 0:
        return None
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if edges.size < 2:
        return 0.0 if np.all(cur == edges[0]) else None
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(ref, edges)[0] / ref.size
    cur_share = np.histogram(cur, edges)[0] / cur.size
    ref_share, cur_share = np.clip(ref_share, EPS, None), np.clip(cur_share, EPS, None)
    return round(float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share))), 6)


def distribution(values) -> dict[str, float]:
    counts = Counter(str(v) for v in values)
    total = sum(counts.values())
    return {k: round(n / total, 6) for k, n in sorted(counts.items())} if total else {}


def js_distance(p: dict[str, float], q: dict[str, float]) -> float | None:
    keys = sorted(set(p) | set(q))
    if not keys or not sum(p.values()) or not sum(q.values()):
        return None
    value = jensenshannon([p.get(k, 0.0) for k in keys], [q.get(k, 0.0) for k in keys], base=2)
    return 0.0 if math.isnan(value) else round(float(value), 6)
