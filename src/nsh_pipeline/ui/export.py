"""CSV and Excel downloads of an answer. The Excel file carries an "About" sheet with the question, the
SQL that produced the numbers and the data version, so a downloaded report keeps its provenance."""
from __future__ import annotations

import io
from datetime import datetime, timezone

import pandas as pd

from nsh_pipeline.api.reports import result_csv


def to_csv(columns: list[str], rows: list[list]) -> bytes:
    return result_csv(columns, rows)


def to_excel(answer: dict) -> bytes:
    """Workbook with the result ("Result") and its provenance ("About")."""
    result = pd.DataFrame(answer.get("rows") or [], columns=answer.get("columns") or [])
    about = pd.DataFrame([
        ("Question", answer.get("question")), ("Summary", answer.get("summary")), ("SQL", answer.get("sql")),
        ("Rows", answer.get("row_count")), ("Data version", answer.get("data_version")),
        ("Model", answer.get("model")), ("Prompt version", answer.get("prompt_version")),
        ("Request id", answer.get("request_id")),
        ("Exported at (UTC)", datetime.now(timezone.utc).isoformat(timespec="seconds")),
        ("Note", "Every number was computed by SQL on the governed warehouse views."),
    ], columns=["Field", "Value"])
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        result.to_excel(writer, sheet_name="Result", index=False)
        about.to_excel(writer, sheet_name="About", index=False)
        for sheet, data in (("Result", result), ("About", about)):
            worksheet = writer.sheets[sheet]
            for i, column in enumerate(data.columns, start=1):
                width = max([len(str(column))] + [len(str(v)) for v in data[column].head(200)])
                worksheet.column_dimensions[worksheet.cell(row=1, column=i).column_letter].width = min(width + 2, 80)
    return buffer.getvalue()
