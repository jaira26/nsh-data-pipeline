"""Warehouse stage: processed Parquet tables -> data/warehouse/arp.duckdb with governed views.

    python -m nsh_pipeline.semantic.warehouse --processed-dir data/processed --params params.yaml
    python -m nsh_pipeline.semantic.warehouse ... --through 2025-04     # data up to the end of April 2025
    python -m nsh_pipeline.semantic.warehouse ... --scoring data/scoring/swipe_risk.parquet

Denial-model scores (Kalpan's scoring.run -> data/scoring/swipe_risk.parquet, threshold in swipe_risk.json)
load into base.swipe_risk and the governed view swipe_risk. Without the file the table is empty, so the view
and the semantic layer are the same with or without a production model.

Layout of the DuckDB file:
    base.*   the processed tables, loaded as-is (dates as DATE). Never queried by the LLM.
    meta.*   build_info (data window, as-of date, row counts). Never queried by the LLM.
    main.*   the governed views (GOVERNED_VIEWS): the only objects the LLM may query. Readable names,
             money in dollars, excluded organisations (NS Demo, NSAI) removed, no name/SSN/nswid columns.

Consumers open the file read-only with ``connect()``. The build writes to a temp file and then replaces the old
one, so a reader never sees half a warehouse.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

from nsh_pipeline.config import load_params

logger = logging.getLogger(__name__)

DEFAULT_PATH = Path("data/warehouse/arp.duckdb")

TABLES = ("clients", "members", "member_benefits", "swipes", "claims", "tickets", "bill_lines", "reserves", "ledger",
          "commissions")

# Tables only generator 2.0+ releases have. Missing Parquet -> an empty base table with this layout, so the
# governed views (and the semantic layer) are the same for every data release.
OPTIONAL_TABLES = {
    "commissions": """
        commission_id VARCHAR, bill_id VARCHAR, client_id VARCHAR, commission_month DATE, plan_name VARCHAR,
        carrier VARCHAR, benefit_type VARCHAR, direction VARCHAR, calculated_by VARCHAR, rate_type VARCHAR,
        rate DOUBLE, amount_usd DOUBLE, enrollment_count BIGINT, carrier_premium_usd DOUBLE, is_adjustment BOOLEAN""",
}

# Denial-model scores (scoring.run's contract plus the threshold from swipe_risk.json).
SCORING_FILE = Path("data/scoring/swipe_risk.parquet")
SCORING_LAYOUT = """
    swipe_id VARCHAR, risk_score DOUBLE, risk_flag BOOLEAN, model_version VARCHAR, scored_at TIMESTAMP,
    threshold DOUBLE"""

# Date columns per table (timezone-aware in Parquet -> plain DATE in the warehouse).
DATE_COLUMNS = {
    "clients": ["client_since"],
    "members": ["hire_date", "term_date"],
    "member_benefits": ["effective_date", "term_date"],
    "swipes": ["service_date"],
    "claims": ["created_at", "closed_at"],
    "tickets": ["created_at", "closed_at"],
    "bill_lines": ["billing_month"],
    "reserves": ["month"],
    "ledger": ["effective_date"],
    "commissions": ["commission_month"],
}

# The event date that decides whether a row exists by the end of a --through month.
EVENT_DATE = {
    "swipes": "service_date",
    "claims": "created_at",
    "tickets": "created_at",
    "bill_lines": "billing_month",
    "reserves": "month",
    "ledger": "effective_date",
    "commissions": "commission_month",
}

# A close after the cut-off had not happened yet at the cut-off: the item is still open.
CLOSE_DATE = {"claims": "closed_at", "tickets": "closed_at"}

# Columns never loaded into the warehouse (direct identifiers). They stay in data/processed only.
DROPPED_COLUMNS = {
    "members": ["first_name", "last_name", "ssn_masked", "nswid"],
    "swipes": ["nswid"],
    "clients": ["ein", "wex_id", "employer_code"],
}

ACTIVE_CLIENTS = "SELECT client_id FROM base.clients WHERE NOT is_excluded_org"


def governed_view_sql(as_of: date) -> dict[str, str]:
    """name -> SELECT of every governed view. ``as_of`` is the reporting date (claims aging)."""
    as_of_sql = f"DATE '{as_of.isoformat()}'"
    return {
        "clients_view": """
            SELECT client_id, name AS client_name, group_size, group_size_bucket, state,
                   CAST(client_type AS VARCHAR) AS client_type, status AS client_status,
                   renewal_month, client_since
            FROM base.clients WHERE NOT is_excluded_org""",
        "members_view": f"""
            SELECT member_id, client_id, age_band, gender, employee_status, coverage_tier, is_vip,
                   hire_date, term_date
            FROM base.members WHERE client_id IN ({ACTIVE_CLIENTS})""",
        "member_benefits_view": f"""
            SELECT member_id, client_id, benefit_type, carrier, plan_name, coverage_tier,
                   effective_date, term_date, is_cobra, premium_usd
            FROM base.member_benefits WHERE client_id IN ({ACTIVE_CLIENTS})""",
        "swipes_view": f"""
            SELECT swipe_id, member_id, client_id, service_date,
                   CAST(date_trunc('month', service_date) AS DATE) AS service_month,
                   amount_usd, paid_usd, denied_usd, status, service_category, is_debit_card,
                   needs_substantiation, ticket_number IS NOT NULL AS has_ticket
            FROM base.swipes WHERE client_id IN ({ACTIVE_CLIENTS})""",
        "claims_view": f"""
            SELECT claim_number, member_id, client_id, service_category, requested_usd, approved_usd,
                   denied_usd, status, escalation, priority,
                   created_at AS created_date, closed_at AS closed_date, closed_at IS NULL AS is_open,
                   date_diff('day', created_at, closed_at) AS days_to_close
            FROM base.claims WHERE client_id IN ({ACTIVE_CLIENTS})""",
        "tickets_view_qs": f"""
            SELECT ticket_number, member_id, client_id, type AS ticket_type, category, status, priority,
                   is_vip, created_at AS created_date, closed_at AS closed_date, closed_at IS NULL AS is_open,
                   date_diff('day', created_at, closed_at) AS days_to_close, sla_breached
            FROM base.tickets WHERE client_id IN ({ACTIVE_CLIENTS})""",
        "bills_view": f"""
            SELECT client_id, billing_month, member_id, plan_name, carrier, premium_usd, admin_fee_usd,
                   reserve_charge_usd, broker_fee_usd, member_count,
                   premium_usd + admin_fee_usd + reserve_charge_usd + broker_fee_usd AS total_billed_usd
            FROM base.bill_lines WHERE client_id IN ({ACTIVE_CLIENTS})""",
        "reserves_pricing": f"""
            SELECT client_id, month, balance_usd, reserves_billed_usd, claims_paid_usd, return_of_reserve_usd,
                   claims_paid_usd / NULLIF(reserves_billed_usd, 0) AS claims_to_reserves_ratio
            FROM base.reserves WHERE client_id IN ({ACTIVE_CLIENTS})""",
        "ledger_view": f"""
            SELECT txn_id, client_id, member_id, source, amount_usd, effective_date, status
            FROM base.ledger WHERE client_id IN ({ACTIVE_CLIENTS})""",
        "commissions_view": f"""
            SELECT commission_id, bill_id, client_id, commission_month, plan_name, carrier, benefit_type,
                   direction, calculated_by, rate_type, rate, amount_usd, CAST(enrollment_count AS BIGINT)
                   AS enrollment_count, carrier_premium_usd, is_adjustment
            FROM base.commissions WHERE client_id IN ({ACTIVE_CLIENTS})""",
        # --- the denial model in the product: one row per scored swipe (no member_id: risk is never shown
        #     next to a member) ---
        "swipe_risk": f"""
            SELECT r.swipe_id, s.client_id, s.service_date,
                   CAST(date_trunc('month', s.service_date) AS DATE) AS service_month,
                   s.service_category, s.amount_usd, s.is_debit_card, s.needs_substantiation,
                   s.status AS actual_status,
                   r.risk_score AS denial_probability, r.risk_flag AS predicted_denied, r.threshold,
                   r.model_version, r.scored_at
            FROM base.swipe_risk r JOIN base.swipes s USING (swipe_id)
            WHERE s.client_id IN ({ACTIVE_CLIENTS})""",
        # --- derived governed views (the phase-1 feature tables that were never merged) ---
        "book_of_business": """
            SELECT c.client_id, c.name AS client_name, c.state, c.group_size_bucket, c.status AS client_status,
                   b.billing_month,
                   CAST(SUM(b.member_count) AS BIGINT) AS enrolled_members,
                   SUM(b.premium_usd) AS premium_usd,
                   SUM(b.admin_fee_usd) AS admin_fee_usd,
                   SUM(b.reserve_charge_usd) AS reserve_charge_usd,
                   SUM(b.broker_fee_usd) AS broker_fee_usd,
                   SUM(b.premium_usd + b.admin_fee_usd + b.reserve_charge_usd + b.broker_fee_usd)
                       AS total_billed_usd
            FROM base.bill_lines b JOIN base.clients c USING (client_id)
            WHERE NOT c.is_excluded_org
            GROUP BY ALL""",
        "pmpm_monthly": f"""
            WITH billed AS (
                SELECT client_id, billing_month AS month, CAST(SUM(member_count) AS BIGINT) AS members,
                       SUM(premium_usd) AS premium_usd
                FROM base.bill_lines GROUP BY ALL
            )
            SELECT b.client_id, b.month, b.members, b.premium_usd,
                   COALESCE(r.claims_paid_usd, 0) AS claims_paid_usd,
                   b.premium_usd / NULLIF(b.members, 0) AS premium_pmpm,
                   COALESCE(r.claims_paid_usd, 0) / NULLIF(b.members, 0) AS claims_pmpm
            FROM billed b LEFT JOIN base.reserves r ON r.client_id = b.client_id AND r.month = b.month
            WHERE b.client_id IN ({ACTIVE_CLIENTS})""",
        "substantiation_rate": f"""
            SELECT client_id, CAST(date_trunc('month', service_date) AS DATE) AS service_month,
                   COUNT(*) AS swipes,
                   COUNT(*) FILTER (WHERE needs_substantiation) AS swipes_needing_substantiation,
                   COUNT(*) FILTER (WHERE needs_substantiation) / COUNT(*) AS substantiation_rate,
                   COUNT(*) FILTER (WHERE status = 'Denied') AS denied_swipes,
                   COUNT(*) FILTER (WHERE status = 'Denied') / COUNT(*) AS denial_rate,
                   SUM(amount_usd) AS amount_usd
            FROM base.swipes WHERE client_id IN ({ACTIVE_CLIENTS})
            GROUP BY ALL""",
        "claims_aging": f"""
            WITH open_claims AS (
                SELECT client_id, requested_usd, date_diff('day', created_at, {as_of_sql}) AS age_days
                FROM base.claims
                WHERE closed_at IS NULL AND created_at <= {as_of_sql} AND client_id IN ({ACTIVE_CLIENTS})
            )
            SELECT client_id,
                   CASE WHEN age_days <= 30 THEN '0-30' WHEN age_days <= 60 THEN '31-60'
                        WHEN age_days <= 90 THEN '61-90' ELSE '90+' END AS aging_bucket,
                   COUNT(*) AS open_claims, SUM(requested_usd) AS requested_usd,
                   {as_of_sql} AS as_of_date
            FROM open_claims GROUP BY ALL""",
    }


GOVERNED_VIEWS = tuple(governed_view_sql(date(2000, 1, 1)))


def _month_end(period: str) -> date:
    """'2025-04' -> date(2025, 4, 30)."""
    return (pd.Period(period, freq="M").end_time).date()


def load_table(processed_dir, name: str, cutoff: date | None = None) -> pd.DataFrame:
    """One processed table with dates as plain dates, identifiers dropped and (optionally) cut at ``cutoff``."""
    df = pd.read_parquet(Path(processed_dir) / f"{name}.parquet")
    df = df.drop(columns=[c for c in DROPPED_COLUMNS.get(name, []) if c in df.columns])
    for col in DATE_COLUMNS.get(name, []):
        # naive UTC midnight; stored as DATE by build_warehouse (explicit cast, so an all-null column keeps its type)
        df[col] = pd.to_datetime(df[col], utc=True).dt.tz_localize(None).dt.normalize()
    if cutoff is not None:
        end = pd.Timestamp(cutoff)
        if name in EVENT_DATE:
            event = df[EVENT_DATE[name]]
            df = df[event.notna() & (event <= end)].reset_index(drop=True)
        if name in CLOSE_DATE:
            col = CLOSE_DATE[name]
            df[col] = df[col].where(df[col].isna() | (df[col] <= end), pd.NaT)
    return df


def load_scoring(path) -> pd.DataFrame | None:
    """swipe_risk.parquet with the threshold from the swipe_risk.json next to it; None when there is no file."""
    path = Path(path)
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    summary = path.with_suffix(".json")
    threshold = json.loads(summary.read_text(encoding="utf-8")).get("threshold") if summary.exists() else None
    df["threshold"] = float(threshold) if threshold is not None else float("nan")
    df["scored_at"] = pd.to_datetime(df["scored_at"], utc=True).dt.tz_localize(None)
    df["swipe_id"] = df["swipe_id"].astype(str)
    return df[["swipe_id", "risk_score", "risk_flag", "model_version", "scored_at", "threshold"]]


def _scoring_info(scores: pd.DataFrame | None) -> dict | None:
    if scores is None or scores.empty:
        return None
    threshold = scores["threshold"].iloc[0]
    return {"model_version": str(scores["model_version"].iloc[0]),
            "threshold": None if pd.isna(threshold) else float(threshold),
            "scored_at": scores["scored_at"].iloc[0].isoformat(), "rows": len(scores)}


def build_warehouse(processed_dir, out_path=DEFAULT_PATH, *, reference_date: date, through: str | None = None,
                    source: dict | None = None, scoring_path=None) -> dict:
    """Build the DuckDB warehouse; return build_info (also stored in meta.build_info)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cutoff = _month_end(through) if through else None
    as_of = min(cutoff, reference_date) if cutoff else reference_date
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.unlink(missing_ok=True)

    con = duckdb.connect(str(tmp_path))
    try:
        con.execute("CREATE SCHEMA base")
        con.execute("CREATE SCHEMA meta")
        rows = {}
        for name in TABLES:
            if name in OPTIONAL_TABLES and not (Path(processed_dir) / f"{name}.parquet").exists():
                con.execute(f"CREATE TABLE base.{name} ({OPTIONAL_TABLES[name]})")
                rows[f"base.{name}"] = 0
                continue
            df = load_table(processed_dir, name, cutoff)
            con.register("_frame", df)
            casts = ", ".join(f"CAST({c} AS DATE) AS {c}" for c in DATE_COLUMNS.get(name, []))
            select = f"SELECT * REPLACE ({casts}) FROM _frame" if casts else "SELECT * FROM _frame"
            con.execute(f"CREATE TABLE base.{name} AS {select}")
            con.unregister("_frame")
            rows[f"base.{name}"] = len(df)
        scores = load_scoring(scoring_path) if scoring_path else None
        if scores is None:
            con.execute(f"CREATE TABLE base.swipe_risk ({SCORING_LAYOUT})")
        else:
            con.register("_frame", scores)
            con.execute("CREATE TABLE base.swipe_risk AS SELECT * REPLACE (CAST(threshold AS DOUBLE) AS threshold) "
                        "FROM _frame")
            con.unregister("_frame")
        rows["base.swipe_risk"] = 0 if scores is None else len(scores)
        for view, sql in governed_view_sql(as_of).items():
            con.execute(f"CREATE VIEW main.{view} AS {sql}")
            rows[view] = con.execute(f"SELECT COUNT(*) FROM main.{view}").fetchone()[0]
        months = con.execute("SELECT MIN(service_month), MAX(service_month) FROM main.swipes_view").fetchone()
        info = {
            "through": through,
            "as_of_date": as_of.isoformat(),
            "first_month": months[0].isoformat() if months[0] else None,
            "last_month": months[1].isoformat() if months[1] else None,
            "governed_views": list(GOVERNED_VIEWS),
            "row_counts": rows,
            "scoring": _scoring_info(scores),
            "source": source or {},
        }
        con.execute("CREATE TABLE meta.build_info (key VARCHAR, value VARCHAR)")
        con.executemany("INSERT INTO meta.build_info VALUES (?, ?)",
                        [(k, json.dumps(v)) for k, v in info.items()])
    finally:
        con.close()
    os.replace(tmp_path, out_path)
    return info


def connect(path=DEFAULT_PATH) -> duckdb.DuckDBPyConnection:
    """Read-only connection to the warehouse (what the engine, evals and tests use)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `dvc repro build_warehouse` first")
    return duckdb.connect(str(path), read_only=True)


def build_info(con: duckdb.DuckDBPyConnection) -> dict:
    """meta.build_info as a dict."""
    return {k: json.loads(v) for k, v in con.execute("SELECT key, value FROM meta.build_info").fetchall()}


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description="Build the read-only DuckDB warehouse with governed views.")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--out", default=None, help="default: params.yaml warehouse.path")
    parser.add_argument("--through", default=None, help="last month to include, YYYY-MM (default: all data)")
    parser.add_argument("--scoring", default=None,
                        help="swipe_risk.parquet (default: params.yaml scoring.out_dir/file; missing -> empty view)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    params = load_params(args.params)
    out = args.out or params.get("warehouse", {}).get("path", DEFAULT_PATH)
    source = {key: params.get(key) for key in ("seed", "scale", "reference_date")}
    source["release_url"] = (params.get("dataset") or {}).get("url")
    scoring = params.get("scoring") or {}
    scoring_path = args.scoring or (Path(scoring["out_dir"]) / scoring.get("file", SCORING_FILE.name)
                                    if scoring.get("out_dir") else SCORING_FILE)
    if not Path(scoring_path).exists():
        logger.warning("No denial-model scores at %s: swipe_risk is empty (run `dvc repro scoring`)", scoring_path)
    info = build_warehouse(args.processed_dir, out, reference_date=date.fromisoformat(params["reference_date"]),
                           through=args.through, source=source, scoring_path=scoring_path)
    print(json.dumps({k: info[k] for k in ("as_of_date", "first_month", "last_month", "row_counts")}, indent=2))
    return info


if __name__ == "__main__":  # pragma: no cover
    main()
