"""A tiny in-test DuckDB with three governed views (clients_view, members_view, swipes_view).

Columns and types come from the semantic layer, so the validator's schema and the database always agree. Rows are
synthetic and deterministic (fixed seed): 5 clients a0...001-005 (the mock tenant partitions in params.yaml),
12 members per client, 10 swipes per member. Used by the guard tests; no files, no network.
"""
from __future__ import annotations

from datetime import date, timedelta

import duckdb
import numpy as np
import pandas as pd

VIEWS = ("clients_view", "members_view", "swipes_view")
CLIENTS = [f"a0{n:022d}" for n in range(1, 6)]
MEMBERS_PER_CLIENT = 12
SWIPES_PER_MEMBER = 10
SEED = 7


def _frames(layer, seed: int = SEED) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    clients = pd.DataFrame({
        "client_id": CLIENTS,
        "client_name": [f"Synthetic Employer {i}" for i in range(1, 6)],
        "group_size": [8, 15, 30, 60, 120],
        "group_size_bucket": ["1-9", "10-24", "25-49", "50-99", "100-249"],
        "state": ["CA", "TX", "NY", "WA", "CO"],
        "client_type": ["Fully Insured", "Level-Funded", "Self-Funded", "Self-Funded", "Level-Funded"],
        "client_status": ["Active"] * 5,
        "renewal_month": [1, 4, 7, 10, 1],
        "client_since": [date(2020 + i, 1, 1) for i in range(5)],
    })
    members = []
    for c, client in enumerate(CLIENTS):
        for m in range(MEMBERS_PER_CLIENT):
            members.append({
                "member_id": f"m-{c + 1}{m:03d}", "client_id": client,
                "age_band": str(rng.choice(["18-25", "26-34", "35-44", "45-54", "55-64"])),
                "gender": str(rng.choice(["F", "M"])),
                "employee_status": str(rng.choice(["Enrolled", "Enrolled", "COBRA Enrolled", "Not Enrolled"])),
                "coverage_tier": str(rng.choice(["EE", "ES", "EC", "EF"])),
                "is_vip": bool(rng.random() < 0.1),
                "hire_date": date(2018, 1, 1) + timedelta(days=int(rng.integers(0, 2000))),
                "term_date": None,
            })
    members = pd.DataFrame(members)
    swipes = []
    for _, member in members.iterrows():
        for s in range(SWIPES_PER_MEMBER):
            service = date(2025, 1, 1) + timedelta(days=int(rng.integers(0, 180)))
            amount = round(float(rng.lognormal(4.3, 0.8)), 2)
            status = str(rng.choice(["Approved", "Approved", "Approved", "Denied", "Partial", "Pended"]))
            denied = amount if status == "Denied" else (round(amount / 3, 2) if status == "Partial" else 0.0)
            swipes.append({
                "swipe_id": f"S{len(swipes):05d}", "member_id": member["member_id"], "client_id": member["client_id"],
                "service_date": service, "service_month": service.replace(day=1), "amount_usd": amount,
                "paid_usd": 0.0 if status in ("Denied", "Pended") else round(amount - denied, 2),
                "denied_usd": denied, "status": status,
                "service_category": str(rng.choice(["Medical", "Dental", "Vision", "Drugs & Medicine"])),
                "is_debit_card": bool(rng.random() < 0.85), "needs_substantiation": bool(rng.random() < 0.2),
                "has_ticket": bool(rng.random() < 0.05),
            })
    frames = {"clients_view": clients, "members_view": members, "swipes_view": pd.DataFrame(swipes)}
    for name, frame in frames.items():  # same columns, same order as the semantic layer
        frames[name] = frame[[c.name for c in layer.columns(name)]]
    return frames


def build_tiny_warehouse(layer, path=":memory:", seed: int = SEED) -> duckdb.DuckDBPyConnection:
    """Create the three views (as tables named like the views) and return an open connection."""
    con = duckdb.connect(str(path))
    for name, frame in _frames(layer, seed).items():
        columns = ", ".join(f"{c.name} {c.type}" for c in layer.columns(name))
        con.execute(f"CREATE TABLE {name} ({columns})")
        con.register("frame", frame)
        con.execute(f"INSERT INTO {name} SELECT * FROM frame")
        con.unregister("frame")
    return con
