"""GET /catalog: what the platform knows, for the app's "Data awareness" panel (NSH design concept).

Read once at startup from the semantic layer (Jairaj: governed views, metrics, glossary, PHI flags) and the
warehouse build record (source tables, row counts, client count, as-of date). Definitions only: no row
values, no member data.
"""
from __future__ import annotations

import logging
from collections import Counter

logger = logging.getLogger(__name__)


def warehouse_info(params: dict) -> dict:
    """The warehouse build record (semantic.warehouse.build_info), or {} when there is no warehouse."""
    path = (params.get("warehouse") or {}).get("path", "data/warehouse/arp.duckdb")
    try:
        from nsh_pipeline.semantic.warehouse import build_info, connect
        con = connect(path)
        try:
            return build_info(con) or {}
        finally:
            con.close()
    except Exception as error:  # noqa: BLE001 - the catalog is informational; the API runs without it
        logger.warning("No warehouse build info (%s): %s", path, error)
        return {}


def build_catalog(params: dict, templates: list[dict] | None = None, layer=None, info: dict | None = None) -> dict:
    """The /catalog body. ``layer`` and ``info`` are injectable for tests."""
    if layer is None:
        try:
            from nsh_pipeline.semantic.layer import load_semantic_layer
            layer = load_semantic_layer()
        except Exception as error:  # noqa: BLE001
            logger.warning("No semantic layer: %s", error)
    info = warehouse_info(params) if info is None else info
    views, metrics, glossary = [], [], []
    if layer is not None:
        for name in layer.views():
            view = layer.view(name)
            views.append({"name": view.name, "domain": view.domain, "description": view.description,
                          "grain": view.grain, "tenant_column": view.tenant_column, "time_column": view.time_column,
                          "columns": [{"name": c.name, "type": c.type, "description": c.description, "phi": c.phi,
                                       "unit": c.unit} for c in view.columns],
                          "phi_columns": list(view.phi_columns)})
        metrics = [{"name": m.name, "label": m.label, "view": m.view, "sql": m.sql, "unit": m.unit,
                    "description": m.description} for m in layer.metrics()]
        glossary = [{"term": t.term, "definition": t.definition, "kind": t.kind, "maps_to": t.maps_to}
                    for t in layer.glossary()]
    counts = info.get("row_counts") or {}
    sources = [{"name": key.split(".", 1)[1], "rows": rows} for key, rows in counts.items() if key.startswith("base.")]
    template_domains = Counter((t.get("domain") or "other") for t in (templates or []))
    view_domains = Counter(v["domain"] for v in views)
    domains = [{"name": d, "views": view_domains.get(d, 0), "templates": template_domains.get(d, 0)}
               for d in sorted(set(view_domains) | set(template_domains))]
    return {"views": views, "metrics": metrics, "glossary": glossary, "sources": sources, "domains": domains,
            "phi_fields": sum(len(v["phi_columns"]) for v in views), "clients_total": counts.get("clients_view"),
            "data_as_of": info.get("as_of_date"), "first_month": info.get("first_month"),
            "last_month": info.get("last_month")}
