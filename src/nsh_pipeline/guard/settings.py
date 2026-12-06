"""The guard section of params.yaml (thresholds and lists the validator and result checks read)."""
from __future__ import annotations

REQUIRED_KEYS = ("dialect", "row_cap", "query_timeout_seconds", "min_cell_size", "internal_roles", "tenant_roles",
                 "person_counts", "result_checks")


def guard_settings(params: dict) -> dict:
    """params.yaml -> guard, checked for the keys the validator needs."""
    settings = params.get("guard")
    if not settings:
        raise ValueError("params.yaml has no 'guard' section")
    missing = [k for k in REQUIRED_KEYS if k not in settings]
    if missing:
        raise ValueError(f"params.yaml -> guard is missing {missing}")
    if int(settings["row_cap"]) < 1:
        raise ValueError("guard.row_cap must be at least 1")
    if float(settings["query_timeout_seconds"]) <= 0:
        raise ValueError("guard.query_timeout_seconds must be positive")
    settings = dict(settings)
    settings["max_client_rows"] = max_client_rows(params, settings)
    return settings


def max_client_rows(params: dict, settings: dict) -> int | None:
    """Most distinct clients a result may hold: the scale's client count x result_checks.client_rows.max_share
    (60 at small scale in CI, 605 at full scale). None when params has no scale."""
    if "scale" not in params or "scales" not in params:
        return None
    from nsh_pipeline.config import scale_settings
    share = float(settings["result_checks"]["client_rows"]["max_share"])
    return int(round(scale_settings(params)["clients"] * share))
