"""The semantic layer YAML must describe the warehouse exactly (YAML <-> database)."""
import pytest

from nsh_pipeline.semantic.layer import load_semantic_layer
from nsh_pipeline.semantic.warehouse import GOVERNED_VIEWS, connect

VIEWS = sorted(GOVERNED_VIEWS)


def test_every_governed_view_has_one_yaml(layer):
    assert layer.views() == VIEWS


@pytest.mark.parametrize("view", VIEWS)
def test_columns_and_types_match_the_database(layer, warehouse_path, view):
    con = connect(warehouse_path)
    database = [(r[0], r[1]) for r in con.execute(f"DESCRIBE {view}").fetchall()]
    assert [(c.name, c.type) for c in layer.columns(view)] == database


@pytest.mark.parametrize("view", VIEWS)
def test_every_metric_runs(layer, warehouse_path, view):
    con = connect(warehouse_path)
    for metric in layer.metrics(view):
        con.execute(f"SELECT {metric.sql} AS {metric.name} FROM {view}").fetchall()


@pytest.mark.parametrize("view", VIEWS)
def test_database_values_are_in_the_enums(layer, warehouse_path, view):
    con = connect(warehouse_path)
    for col in layer.columns(view):
        if not col.enum:
            continue
        values = {r[0] for r in con.execute(f"SELECT DISTINCT {col.name} FROM {view}").fetchall()}
        assert values - {None} <= set(col.enum), f"{view}.{col.name}"


def test_tenant_and_time_columns_exist(layer):
    for name in layer.views():
        view = layer.view(name)
        names = {c.name for c in view.columns}
        assert view.tenant_column in names, name
        assert view.time_column is None or view.time_column in names, name


def test_member_id_is_flagged_phi_everywhere(layer):
    for name in layer.views():
        for col in layer.columns(name):
            if col.name == "member_id":
                assert col.phi, name


def test_schema_context_has_no_phi_columns(layer):
    text = layer.schema_context()
    assert "member_id" not in text
    assert "VIEW swipes_view" in text


def test_metric_names_are_unique(layer):
    names = [m.name for m in layer.metrics()]
    assert len(names) == len(set(names))


def test_glossary_maps_to_real_objects(layer):
    metric_names = {(m.view, m.name) for m in layer.metrics()}
    for term in layer.glossary():
        target = term.maps_to.split(" ")[0]  # "view.column = 'x'" -> "view.column"
        view, _, item = target.partition(".")
        layer.view(view)
        if not item:
            continue
        if term.kind == "metric":
            assert (view, item) in metric_names, term.term
        else:
            layer.view(view).column(item)


def test_unknown_view_is_rejected(layer):
    with pytest.raises(KeyError):
        layer.view("base.swipes")


def test_duplicate_view_names_are_rejected(tmp_path):
    for name in ("a.yaml", "b.yaml"):
        (tmp_path / name).write_text(
            "view: dup\ndomain: cards\ndescription: x\ngrain: x\ntenant_column: client_id\ncolumns: []\n")
    with pytest.raises(ValueError, match="defined twice"):
        load_semantic_layer(tmp_path)
