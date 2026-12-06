"""Users and roles, the golden stand-in engine on a tiny warehouse, and loading the production denial model."""
import json

import duckdb
import pytest

from nsh_pipeline.api.auth import AuthError, User, email_from_iap, load_users, resolve_user
from nsh_pipeline.api.denial import DenialModelUnavailable, from_model_dir, from_registry, load_denial_model
from nsh_pipeline.api.engine import (
    EngineAnswer, FakeEngine, GoldenEngine, answer_fields, load_engine, normalize_question,
)
from nsh_pipeline.modeling.dataset import FEATURE_COLUMNS, load_split
from nsh_pipeline.registry.backends import LocalRegistry
from nsh_pipeline.registry.bundle import build_bundle

from tests.api.test_app import SWIPE

INTERNAL = User("analyst@example.com", "internal")
BROKER = User("broker@example.com", "broker", ("C001",))


# --- users and roles -------------------------------------------------------------------------------

def test_users_need_a_known_role_and_a_scope():
    users = load_users({"A@Example.com": {"role": "internal"}, "b@example.com": {"role": "client", "client_ids": [7]}})
    assert users["a@example.com"].scope == () and users["b@example.com"].scope == ("7",)
    with pytest.raises(ValueError, match="role"):
        load_users({"x@example.com": {"role": "admin"}})
    with pytest.raises(ValueError, match="client_ids"):
        load_users({"x@example.com": {"role": "broker"}})


def test_identity_resolution():
    users = load_users({"a@example.com": {"role": "internal"}})
    assert email_from_iap("accounts.google.com:A@example.com") == "a@example.com" and email_from_iap(None) is None
    user = resolve_user({"x-goog-authenticated-user-email": "accounts.google.com:a@example.com"}, users,
                        trust_iap_header=True, dev_user=None)
    assert user.role == "internal"
    with pytest.raises(AuthError) as error:
        resolve_user({}, users, trust_iap_header=False, dev_user=None)
    assert error.value.status_code == 401


# --- engines ---------------------------------------------------------------------------------------

@pytest.fixture()
def tiny_warehouse(tmp_path):
    path = tmp_path / "arp.duckdb"
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE swipes AS SELECT * FROM (VALUES ('Dental', 'Denied'), ('Dental', 'Approved'), "
                "('Medical', 'Approved')) AS t(service_category, status)")
    con.execute("CREATE VIEW swipes_view AS SELECT * FROM swipes")
    con.close()
    return path


QUESTIONS = [{"id": "q1", "question": "What is the swipe denial rate for each service category?",
              "golden_sql": "SELECT service_category, AVG(CASE WHEN status = 'Denied' THEN 1.0 ELSE 0.0 END) "
                            "AS denial_rate FROM swipes_view GROUP BY service_category ORDER BY service_category"}]


def test_golden_engine_answers_golden_questions_for_internal_users_only(tiny_warehouse):
    engine = GoldenEngine.from_files(_write_questions(tiny_warehouse.parent), tiny_warehouse, data_version="d1")
    answer = engine.ask("what is the swipe denial rate for each service category", INTERNAL)
    assert answer.status == "ok" and answer.columns == ["service_category", "denial_rate"]
    assert answer.rows == [["Dental", 0.5], ["Medical", 0.0]] and answer.row_count == 2
    assert engine.ask("How many bananas?", INTERNAL).status == "clarify"
    refused = engine.ask(QUESTIONS[0]["question"], BROKER)
    assert refused.status == "refused" and "tenant filter" in refused.reasons[0]


def _write_questions(folder):
    path = folder / "questions.jsonl"
    path.write_text("\n".join(json.dumps(q) for q in QUESTIONS) + "\n", encoding="utf-8")
    return path


def test_load_engine_by_name(tiny_warehouse, tmp_path):
    assert isinstance(load_engine({"engine": "fake"}, {}), FakeEngine)
    source = tmp_path / "golden_source.yaml"
    source.write_text(json.dumps({"questions": QUESTIONS}), encoding="utf-8")  # JSON is valid YAML
    engine = load_engine({"engine": "golden", "max_rows": 10, "data_version": "d"},
                         {"golden": {"out": str(tmp_path / "missing.jsonl"), "source": str(source)},
                          "warehouse": {"path": str(tiny_warehouse)}})
    assert isinstance(engine, GoldenEngine) and engine.ask(QUESTIONS[0]["question"], INTERNAL).status == "ok"
    with pytest.raises(ValueError, match="api.engine"):
        load_engine({"engine": "gpt"}, {})


def test_answer_fields_reads_any_answer_object():
    fields = answer_fields(EngineAnswer(question="q", status="ok", rows=[("a", 1)]))
    assert fields["rows"] == [["a", 1]] and fields["row_count"] == 0 and fields["reasons"] == []
    assert normalize_question("  What's the RATE, by state?? ") == "what s the rate by state"


# --- denial model ----------------------------------------------------------------------------------

@pytest.fixture()
def reports_dir(tmp_path):
    folder = tmp_path / "reports"
    folder.mkdir()
    (folder / "bias.json").write_text(json.dumps({"selected_model": "logistic_regression", "threshold": 0.42}),
                                      encoding="utf-8")
    return folder


def test_model_from_a_local_folder_uses_the_bias_report_threshold(stub_model_dir, reports_dir):
    model = from_model_dir(stub_model_dir / "best", reports_dir)
    assert model.threshold == 0.42 and model.model_name == "logistic_regression"
    swipes = load_split("test", "tests/fixtures/training")[FEATURE_COLUMNS].head(3).to_dict("records")
    predictions = model.predict(swipes)
    assert len(predictions) == 3
    assert all((p["denial_probability"] >= 0.42) == p["predicted_denied"] for p in predictions)
    assert model.predict([SWIPE])[0].keys() == {"denial_probability", "predicted_denied"}


def test_model_from_folder_needs_a_threshold(stub_model_dir, tmp_path):
    with pytest.raises(DenialModelUnavailable):
        from_model_dir(stub_model_dir / "best", tmp_path)
    (tmp_path / "validation.json").write_text(json.dumps({"model_name": "logistic_regression", "threshold": 0.3}))
    assert from_model_dir(stub_model_dir / "best", tmp_path).threshold == 0.3


def test_production_model_comes_from_the_registry_pointer(stub_model_dir, reports_dir, tmp_path):
    registry_dir = tmp_path / "registry"
    registry = LocalRegistry(registry_dir)
    bundle = build_bundle(tmp_path / "build" / "bundle.tar.gz", stub_model_dir / "best", {"version": "v1"},
                          {"bias.json": reports_dir / "bias.json"})
    registry.push(bundle, "v20261204-000000-abc1234")
    settings = {"backend": "local", "local_dir": str(registry_dir)}
    with pytest.raises(DenialModelUnavailable, match="no production model"):
        from_registry(settings, tmp_path / "cache0", env={})
    registry.set_production({"version": "v20261204-000000-abc1234", "model_name": "logistic_regression",
                             "threshold": 0.37})
    model = from_registry(settings, tmp_path / "cache", env={})
    assert (model.version, model.threshold, model.source) == ("v20261204-000000-abc1234", 0.37, "registry:local")
    registry.set_production({"version": "v20261204-000000-abc1234", "model_name": "logistic_regression"})
    assert from_registry(settings, tmp_path / "cache2", env={}).threshold == 0.42  # from the bundle's bias.json


def test_load_denial_model_is_none_when_nothing_is_published(tmp_path, stub_model_dir, reports_dir):
    params = {"registry": {"backend": "local", "local_dir": str(tmp_path / "empty")}}
    assert load_denial_model({}, params) is None
    model = load_denial_model({"denial_model_dir": str(stub_model_dir / "best"),
                               "denial_reports_dir": str(reports_dir)}, params)
    assert model.threshold == 0.42


def test_engine_can_be_switched_by_environment(monkeypatch):
    from nsh_pipeline.api.app import api_settings

    assert api_settings({"api": {"engine": "golden"}})["engine"] == "golden"
    monkeypatch.setenv("API_ENGINE", "nl2sql")             # Cloud Run: deploy/deploy_llm.sh sets this
    assert api_settings({"api": {"engine": "golden"}})["engine"] == "nl2sql"
