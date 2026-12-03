"""Commissions (generator 2.0+): raw records -> processed table that passes the strict schema."""
import shutil

import pandas as pd

from nsh_pipeline.constants import EXCLUDED_ORG_IDS
from nsh_pipeline.preprocess.flatten import COMMISSION_COLUMNS, clean_commissions
from nsh_pipeline.preprocess.run import load_raw, run_preprocess
from nsh_pipeline.utils.io import write_jsonl
from nsh_pipeline.validation.schemas import validate_frame
from nsh_pipeline.validation.schemas.processed import PROCESSED_SCHEMAS

CLIENT = "a00000000000000000000001"
EXCLUDED = sorted(EXCLUDED_ORG_IDS)[0]


def record(n, client=CLIENT, *, direction="AR", amount=20.78, adjustment=False, month=8):
    return {
        "_id": f"f3{n:022d}", "bill": "f00000000000000000000001", "client": client, "employee": None,
        "clientBenefit": "NSW BCBS 2000/4000", "carrier": "BCBS", "benefitType": "Medical",
        "direction": direction, "calculatedBy": "PMPM", "rateType": "percent" if direction == "AR" else "dollar",
        "rate": 0.0272 if direction == "AR" else 12.5, "amount": amount, "enrollmentCount": 1,
        "carrierPremium": 763.82, "year": 2023, "month": month, "isAdjustment": adjustment,
    }


RECORDS = [
    record(1),
    record(2, direction="AP", amount=12.5),
    record(3, amount=-40.0, adjustment=True, month=12),
    record(4, client=EXCLUDED),
]


def test_clean_commissions_columns_months_and_exclusions():
    df = clean_commissions(RECORDS)
    assert list(df.columns) == COMMISSION_COLUMNS
    assert len(df) == 3  # excluded org dropped
    assert str(df.loc[0, "commission_month"]) == "2023-08-01 00:00:00+00:00"
    assert df.loc[2, "amount_usd"] == -40.0 and bool(df.loc[2, "is_adjustment"])


def test_clean_commissions_pass_the_schema():
    df = clean_commissions(RECORDS)
    result = validate_frame(df, PROCESSED_SCHEMAS["commissions"], "commissions")
    assert result["status"] == "passed", result["errors"]


def test_bad_direction_fails_the_schema():
    df = clean_commissions([record(1, direction="XX")])
    assert validate_frame(df, PROCESSED_SCHEMAS["commissions"], "commissions")["status"] == "failed"


def test_commissions_are_optional_in_preprocessing(sample_raw_dir, tmp_path):
    assert "commissions" not in load_raw(sample_raw_dir)  # v1-shaped data: no new table
    raw = tmp_path / "raw"
    shutil.copytree(sample_raw_dir, raw)
    write_jsonl(RECORDS, raw / "commissions.jsonl")
    counts = run_preprocess(raw, tmp_path / "processed", "2025-06-15")
    assert counts["commissions"] == 3
    assert len(pd.read_parquet(tmp_path / "processed" / "commissions.parquet")) == 3
