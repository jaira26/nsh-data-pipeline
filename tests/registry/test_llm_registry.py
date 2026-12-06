"""LLM registry (nsh-sql-model): bundle, checksum, gate-and-accuracy decision, promotion, rollback, fetch."""
import json

import pytest

from nsh_pipeline.registry import llm
from nsh_pipeline.registry.backends import RegistryError


def params_for(tmp_path):
    return {"registry": {"backend": "local", "local_dir": str(tmp_path / "denial"), "gcp": {"package": "d"},
                         "llm": {"local_dir": str(tmp_path / "llm"),
                                 "decision_file": str(tmp_path / "decision.json")}}}


def export_dir(tmp_path, name="run", payload=b"GGUF-1"):
    folder = tmp_path / name
    folder.mkdir()
    (folder / "model.gguf").write_bytes(payload)
    (folder / "Modelfile").write_text("FROM ./model.gguf\n")
    (folder / "model_card.md").write_text("# nsh-sql\n")
    (folder / "run.json").write_text(json.dumps({"model_name": "qwen2.5-coder-1.5b-arp-lora",
                                                 "base_model": "Qwen/Qwen2.5-Coder-1.5B-Instruct"}))
    return folder


def eval_file(tmp_path, accuracy, passed=True, name="eval.json"):
    path = tmp_path / name
    path.write_text(json.dumps({"split": "validation", "model": "m", "execution_accuracy": accuracy,
                                "plan_accuracy": 0.9, "phi_leaks": 0, "gate": {"passed": passed}}))
    return path


def test_register_promotes_only_a_passing_model_that_is_not_worse(tmp_path):
    params = params_for(tmp_path)
    first = llm.register(params, export_dir(tmp_path, "a"), eval_file(tmp_path, 0.86, name="a.json"),
                         version="v1", source="northeastern-hpc", promote=True)
    assert first["promoted"] and first["reason"].startswith("first version")
    production = llm.llm_registry(params).get_production()
    assert production["version"] == "v1" and production["metrics"]["execution_accuracy"] == 0.86
    assert production["source"] == "northeastern-hpc" and production["gguf_sha256"].startswith("sha256:")

    worse = llm.register(params, export_dir(tmp_path, "b"), eval_file(tmp_path, 0.80, name="b.json"),
                         version="v2", promote=True)
    assert not worse["promoted"] and "kept production v1" in worse["reason"]
    failed = llm.register(params, export_dir(tmp_path, "c"), eval_file(tmp_path, 0.95, False, "c.json"),
                          version="v3", promote=True)
    assert not failed["promoted"] and "gate failed" in failed["reason"]
    better = llm.register(params, export_dir(tmp_path, "d"), eval_file(tmp_path, 0.90, name="d.json"),
                          version="v4", promote=True)
    assert better["promoted"] and llm.llm_registry(params).get_production()["previous_version"] == "v1"
    assert llm.llm_registry(params).list_versions() == ["v1", "v2", "v3", "v4"]


def test_register_without_promote_stores_only(tmp_path):
    params = params_for(tmp_path)
    decision = llm.register(params, export_dir(tmp_path), eval_file(tmp_path, 0.9), version="v1")
    assert not decision["promoted"] and decision["would_promote"] and decision["reason"].startswith("stored")
    assert llm.llm_registry(params).get_production() is None


def test_manual_rollback_and_fetch_checks_the_checksum(tmp_path):
    params = params_for(tmp_path)
    llm.register(params, export_dir(tmp_path, "a", b"one"), eval_file(tmp_path, 0.86, name="a.json"),
                 version="v1", promote=True)
    llm.register(params, export_dir(tmp_path, "b", b"two"), eval_file(tmp_path, 0.90, name="b.json"),
                 version="v2", promote=True)
    rollback = llm.promote_version(params, "v1", reason="manual rollback")
    assert rollback["previous_version"] == "v2"
    manifest = llm.fetch(params, "production", tmp_path / "out")
    assert manifest["version"] == "v1" and (tmp_path / "out" / "model.gguf").read_bytes() == b"one"
    assert (tmp_path / "out" / "Modelfile").exists() and (tmp_path / "out" / "eval.json").exists()
    with pytest.raises(RegistryError, match="not in the LLM registry"):
        llm.promote_version(params, "v9")


def test_bundle_needs_the_model_files_and_cli_writes_the_decision(tmp_path, monkeypatch, capsys):
    params = params_for(tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(RegistryError, match="model.gguf"):
        llm.build_bundle(empty, eval_file(tmp_path, 0.9), tmp_path, version="v1", source="x")
    monkeypatch.setattr(llm, "load_params", lambda path: params)
    assert llm.main(["register", "--model-dir", str(export_dir(tmp_path)), "--eval", str(eval_file(tmp_path, 0.9)),
                     "--version", "v1", "--promote"]) == 0
    assert json.loads((tmp_path / "decision.json").read_text())["promoted"] is True
    assert llm.main(["fetch", "--version", "v7", "--dest", str(tmp_path / "x")]) == 1
    assert "error:" in capsys.readouterr().err
