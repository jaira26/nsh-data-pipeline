import json

import duckdb
import pytest

from nsh_pipeline.deploy.stage import StageError, image_tag, stage
from nsh_pipeline.registry.backends import LocalRegistry

VERSION = "v20261204-182504-fa01231"


def write_warehouse(path, scored_by):
    """A warehouse whose meta.build_info says which model scored swipe_risk (None: not scored)."""
    path.unlink(missing_ok=True)
    con = duckdb.connect(str(path))
    con.execute("CREATE SCHEMA meta")
    con.execute("CREATE TABLE meta.build_info (key VARCHAR, value VARCHAR)")
    scoring = {"model_version": scored_by, "rows": 10} if scored_by else None
    con.execute("INSERT INTO meta.build_info VALUES ('scoring', ?)", [json.dumps(scoring)])
    con.close()


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """A local registry with one production version, a warehouse file and params pointing at both."""
    monkeypatch.chdir(tmp_path)
    registry = LocalRegistry(tmp_path / "registry")
    bundle = tmp_path / "bundle.tar.gz"
    bundle.write_bytes(b"fake bundle")
    registry.push(bundle, VERSION)
    registry.set_production({"version": VERSION, "model_name": "logistic_regression", "threshold": 0.43,
                             "data_version": "data-v2.0", "metrics": {"pr_auc": 0.25}})
    (tmp_path / "data" / "warehouse").mkdir(parents=True)
    write_warehouse(tmp_path / "data" / "warehouse" / "arp.duckdb", VERSION)
    params = {"registry": {"backend": "local", "local_dir": str(tmp_path / "registry")},
              "warehouse": {"path": "data/warehouse/arp.duckdb"}, "api": {"engine": "golden"}}
    return params, registry, tmp_path


def test_stage_writes_a_one_version_local_registry(setup):
    params, registry, root = setup
    staged = stage(params, root / "build/serve", env={"GITHUB_SHA": "abcdef1234567"})

    served = LocalRegistry(root / "build/serve/registry")  # what the container reads with REGISTRY_BACKEND=local
    assert served.get_production()["version"] == VERSION
    assert served.list_versions() == [VERSION]
    assert (root / "build/serve/registry/versions" / VERSION / "bundle.tar.gz").read_bytes() == b"fake bundle"
    assert (root / "build/serve/data/warehouse/arp.duckdb").exists()
    assert staged["swipe_risk_model_version"] == VERSION
    assert staged["image_tag"] == f"{VERSION}-abcdef1"
    assert staged["threshold"] == 0.43 and staged["registry_backend"] == "local"
    assert json.loads((root / "build/serve/stage.json").read_text())["model_version"] == VERSION


def test_stage_removes_leftovers_from_an_earlier_run(setup):
    params, registry, root = setup
    old = root / "build/serve/registry/versions/v-old"
    old.mkdir(parents=True)
    stage(params, root / "build/serve", env={"GITHUB_SHA": "abcdef1"})
    assert not old.exists()


def test_no_production_model_is_an_error(setup):
    params, registry, root = setup
    (root / "registry" / "production.json").unlink()
    with pytest.raises(StageError, match="no production model"):
        stage(params, root / "build/serve", env={"GITHUB_SHA": "abcdef1"})


def test_golden_engine_needs_the_warehouse(setup):
    params, registry, root = setup
    (root / "data/warehouse/arp.duckdb").unlink()
    with pytest.raises(StageError, match="build_warehouse"):
        stage(params, root / "build/serve", env={"GITHUB_SHA": "abcdef1"})
    params["api"]["engine"] = "fake"  # engines that do not read the warehouse stage without it
    assert stage(params, root / "build/serve", env={"GITHUB_SHA": "abcdef1"})["warehouse"] is None


def test_image_tag_is_version_plus_short_sha():
    assert image_tag(VERSION, "0123456789abcdef") == f"{VERSION}-0123456"


@pytest.mark.parametrize("scored_by", ["v20261101-000000-0000000", None])
def test_scores_from_another_model_block_the_deploy(setup, scored_by):
    params, registry, root = setup
    write_warehouse(root / "data/warehouse/arp.duckdb", scored_by)
    with pytest.raises(StageError, match="re-score before deploying"):
        stage(params, root / "build/serve", env={"GITHUB_SHA": "abcdef1"})
    params["deploy"] = {"require_current_scores": False}  # explicit opt-out, e.g. a code-only hotfix
    assert stage(params, root / "build/serve", env={"GITHUB_SHA": "abcdef1"})["swipe_risk_model_version"] == scored_by
