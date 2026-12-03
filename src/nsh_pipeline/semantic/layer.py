"""The semantic layer: what the LLM may query and what the words mean.

    layer = load_semantic_layer()            # semantic_layer/*.yaml + glossary.yaml
    layer.views()                            # ["book_of_business", "claims_aging", ...]
    layer.columns("swipes_view")             # [Column(name="swipe_id", type="VARCHAR", ...), ...]
    layer.metrics()                          # every metric, each knowing its view
    layer.glossary()                         # [Term(term="denial rate", maps_to="swipes_view.denial_rate"), ...]

One YAML file per governed view (see semantic_layer/swipes_view.yaml for the full format). The layer is the
single source of truth for the prompt (Kalpan), the validator (Raj) and the question generators (golden,
finetune_data); tests check it against the warehouse.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_DIR = Path(__file__).resolve().parents[3] / "semantic_layer"
GLOSSARY_FILE = "glossary.yaml"


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    description: str
    phi: bool = False
    unit: str | None = None
    enum: tuple = ()
    dimension: bool = False
    label: str | None = None


@dataclass(frozen=True)
class Metric:
    name: str
    view: str
    sql: str
    label: str
    description: str
    unit: str | None = None


@dataclass(frozen=True)
class Join:
    view: str
    condition: str
    relationship: str


@dataclass(frozen=True)
class View:
    name: str
    domain: str
    description: str
    grain: str
    tenant_column: str
    time_column: str | None
    columns: tuple[Column, ...]
    joins: tuple[Join, ...] = ()
    metrics: tuple[Metric, ...] = ()
    monthly_questions: bool = True  # false when time_column is not an activity date (e.g. hire_date)

    def column(self, name: str) -> Column:
        for col in self.columns:
            if col.name == name:
                return col
        raise KeyError(f"{self.name} has no column {name!r}")

    @property
    def dimensions(self) -> tuple[Column, ...]:
        return tuple(c for c in self.columns if c.dimension)

    @property
    def phi_columns(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns if c.phi)


@dataclass(frozen=True)
class Term:
    term: str
    definition: str
    kind: str
    maps_to: str
    synonyms: tuple[str, ...] = ()


@dataclass
class SemanticLayer:
    view_map: dict[str, View]
    terms: list[Term] = field(default_factory=list)

    def views(self) -> list[str]:
        return sorted(self.view_map)

    def view(self, name: str) -> View:
        if name not in self.view_map:
            raise KeyError(f"{name!r} is not a governed view")
        return self.view_map[name]

    def columns(self, view: str) -> list[Column]:
        return list(self.view(view).columns)

    def metrics(self, view: str | None = None) -> list[Metric]:
        views = [self.view(view)] if view else [self.view_map[v] for v in self.views()]
        return [m for v in views for m in v.metrics]

    def metric(self, name: str) -> Metric:
        for metric in self.metrics():
            if metric.name == name:
                return metric
        raise KeyError(f"unknown metric {name!r}")

    def glossary(self) -> list[Term]:
        return list(self.terms)

    def phi_columns(self) -> dict[str, tuple[str, ...]]:
        """view -> PHI columns (the validator rejects selecting them)."""
        return {name: view.phi_columns for name, view in self.view_map.items()}

    def schema_context(self, views: list[str] | None = None) -> str:
        """Compact, PHI-free schema text for a prompt: one block per view."""
        lines = []
        for name in views or self.views():
            view = self.view(name)
            lines.append(f"VIEW {name} -- {view.grain}. {view.description.strip()}")
            for col in view.columns:
                if col.phi:
                    continue
                extra = f" [{', '.join(map(str, col.enum))}]" if col.enum else ""
                unit = f" ({col.unit})" if col.unit else ""
                lines.append(f"  {col.name} {col.type}{unit}: {col.description}{extra}")
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"


def _view_from_dict(raw: dict) -> View:
    name = raw["view"]
    columns = tuple(
        Column(name=c["name"], type=c["type"], description=c["description"], phi=bool(c.get("phi", False)),
               unit=c.get("unit"), enum=tuple(c.get("enum") or ()), dimension=bool(c.get("dimension", False)),
               label=c.get("label"))
        for c in raw["columns"]
    )
    joins = tuple(Join(view=j["view"], condition=j["condition"], relationship=j["relationship"])
                  for j in raw.get("joins") or [])
    metrics = tuple(Metric(name=m["name"], view=name, sql=m["sql"], label=m["label"],
                           description=m["description"], unit=m.get("unit"))
                    for m in raw.get("metrics") or [])
    return View(name=name, domain=raw["domain"], description=raw["description"], grain=raw["grain"],
                tenant_column=raw["tenant_column"], time_column=raw.get("time_column"), columns=columns,
                joins=joins, metrics=metrics, monthly_questions=bool(raw.get("monthly_questions", True)))


def load_semantic_layer(directory=DEFAULT_DIR) -> SemanticLayer:
    """Read every view YAML and the glossary from ``directory``."""
    directory = Path(directory)
    views = {}
    for path in sorted(directory.glob("*.yaml")):
        if path.name == GLOSSARY_FILE:
            continue
        view = _view_from_dict(yaml.safe_load(path.read_text(encoding="utf-8")))
        if view.name in views:
            raise ValueError(f"view {view.name!r} defined twice")
        views[view.name] = view
    terms = []
    glossary_path = directory / GLOSSARY_FILE
    if glossary_path.exists():
        raw = yaml.safe_load(glossary_path.read_text(encoding="utf-8")) or {}
        terms = [Term(term=t["term"], definition=t["definition"], kind=t["kind"], maps_to=t["maps_to"],
                      synonyms=tuple(t.get("synonyms") or ())) for t in raw.get("terms", [])]
    return SemanticLayer(view_map=views, terms=terms)
