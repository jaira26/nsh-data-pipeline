"""The guard section of params.yaml (thresholds and lists the validator and result checks read)."""
from __future__ import annotations

REQUIRED_KEYS = ("dialect", "row_cap", "min_cell_size", "internal_roles", "tenant_roles", "result_checks")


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
    return settings
