"""Registry for the fine-tuned text-to-SQL model (final phase, Hiral): `nsh-sql-model/<version>`.

One version = one bundle.tar.gz:

    manifest.json           version, model name, base model, source, gguf sha256, eval summary, registered_at
    model/model.gguf        the quantized model Ollama serves (finetune/export.py)
    model/Modelfile
    model_card.md           (when present)
    reports/eval.json       the eval gate on the validation split (required: no gate, no version)
    reports/fairness.json   (when present)

Same backends as the denial-model registry (registry/backends.py): a local folder (tests, offline) or Artifact
Registry, generic repository `nsh-models`, package `nsh-sql-model` with the production pointer
`nsh-sql-model-production` (one small version per promotion or rollback; the newest wins).

    python -m nsh_pipeline.registry.llm register --model-dir DIR --eval eval.json [--fairness f.json]
           [--card model_card.md] [--source text] [--version V] [--promote]
    python -m nsh_pipeline.registry.llm promote --version V          # manual promotion or rollback
    python -m nsh_pipeline.registry.llm production                   # the production record (JSON) or null
    python -m nsh_pipeline.registry.llm fetch --version V|production --dest DIR

`register --promote` moves the production pointer only when the eval gate passed and execution accuracy is
not below production's by more than `registry.llm.min_improvement`; otherwise the version is stored and
production kept. Every call writes its decision to `registry.llm.decision_file` for the workflows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from nsh_pipeline.config import load_params
from nsh_pipeline.registry.backends import RegistryError, make_registry
from nsh_pipeline.registry.bundle import BUNDLE_NAME, check_version, make_version

DEFAULTS = {"package": "nsh-sql-model", "local_dir": "registry/llm", "min_improvement": 0.0,
            "decision_file": "reports/llm_registry/decision.json"}
METRICS = ("execution_accuracy", "plan_accuracy", "success_rate", "refusal_rate", "phi_leaks", "tenant_leaks",
           "latency_p50", "latency_p95")
MODEL_FILES = ("model.gguf", "Modelfile")


def llm_settings(params: dict) -> dict:
    return {**DEFAULTS, **((params.get("registry") or {}).get("llm") or {})}


def llm_registry(params: dict, env: dict | None = None):
    """The denial registry's backend with the LLM package and folder."""
    registry = params.get("registry") or {}
    llm = llm_settings(params)
    settings = {**registry, "local_dir": llm["local_dir"],
                "gcp": {**(registry.get("gcp") or {}), "package": llm["package"]}}
    return make_registry(settings, env)


def sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def eval_summary(report: dict) -> dict:
    gate = report.get("gate") or {}
    return {"split": report.get("split"), "model": report.get("model"), "passed": bool(gate.get("passed")),
            **{key: report.get(key) for key in METRICS if key in report}}


def build_bundle(model_dir, eval_report, out_dir, *, version: str, source: str, fairness=None, card=None) -> Path:
    """bundle.tar.gz in out_dir from an export folder (model.gguf + Modelfile) and its reports."""
    model_dir = Path(model_dir)
    missing = [name for name in MODEL_FILES if not (model_dir / name).exists()]
    if missing:
        raise RegistryError(f"{model_dir} has no {', '.join(missing)} (python -m nsh_pipeline.finetune.export)")
    report = json.loads(Path(eval_report).read_text(encoding="utf-8"))
    card = Path(card) if card else model_dir / "model_card.md"
    run = json.loads((model_dir / "run.json").read_text(encoding="utf-8")) if (model_dir / "run.json").exists() else {}
    manifest = {"version": check_version(version), "model_name": run.get("model_name") or report.get("model"),
                "base_model": run.get("base_model"), "source": source,
                "gguf_sha256": sha256(model_dir / "model.gguf"), "eval": eval_summary(report),
                "fairness": bool(fairness), "registered_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    out = Path(out_dir) / BUNDLE_NAME
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w:gz") as tar:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            tar.add(path, "manifest.json")
        for name in MODEL_FILES:
            tar.add(model_dir / name, f"model/{name}")
        tar.add(eval_report, "reports/eval.json")
        if fairness:
            tar.add(fairness, "reports/fairness.json")
        if card.exists():
            tar.add(card, "model_card.md")
    return out


def decide(candidate: dict, production: dict | None, min_improvement: float = 0.0) -> tuple[bool, str]:
    """(promote?, reason): the gate must pass, and accuracy must not fall below production's."""
    if not candidate["passed"]:
        return False, "eval gate failed: production kept"
    if production is None:
        return True, "first version: no production model yet"
    new = candidate.get("execution_accuracy") or 0.0
    old = (production.get("metrics") or {}).get("execution_accuracy") or 0.0
    if new + 1e-9 < old + min_improvement:
        return False, (f"kept production {production['version']}: execution accuracy {new:.3f} < "
                       f"{old:.3f} + {min_improvement}")
    return True, f"execution accuracy {new:.3f} >= production {production['version']} {old:.3f} + {min_improvement}"


def production_record(manifest: dict, previous: dict | None, uri: str, backend: str, reason: str) -> dict:
    return {"version": manifest["version"], "model_name": manifest.get("model_name"),
            "gguf_sha256": manifest.get("gguf_sha256"), "source": manifest.get("source"),
            "metrics": manifest.get("eval") or {}, "previous_version": (previous or {}).get("version"),
            "promoted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "uri": uri,
            "backend": backend, "reason": reason}


def read_manifest(bundle_path) -> dict:
    with tarfile.open(bundle_path, "r:gz") as tar:
        return json.load(tar.extractfile("manifest.json"))


def extract(bundle_path, dest) -> dict:
    """model.gguf, Modelfile and the reports into dest; returns the manifest."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_path, "r:gz") as tar:
        for member in tar.getmembers():
            if member.isfile() and not member.name.startswith("/") and ".." not in Path(member.name).parts:
                target = dest / Path(member.name).name
                with tar.extractfile(member) as src, open(target, "wb") as dst:
                    dst.write(src.read())
    manifest = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
    if sha256(dest / "model.gguf") != manifest.get("gguf_sha256"):
        raise RegistryError(f"model.gguf in {bundle_path} does not match its manifest checksum")
    return manifest


def register(params: dict, model_dir, eval_report, *, version: str | None = None, source: str = "unknown",
             fairness=None, card=None, promote: bool = False, registry=None) -> dict:
    registry = registry or llm_registry(params)
    version = version or make_version(os.environ.get("GITHUB_SHA"))
    with tempfile.TemporaryDirectory() as tmp:
        bundle = build_bundle(model_dir, eval_report, tmp, version=version, source=source, fairness=fairness,
                              card=card)
        manifest = read_manifest(bundle)
        uri = registry.push(bundle, version)
    production = registry.get_production()
    promoted, reason = decide(manifest["eval"], production, float(llm_settings(params)["min_improvement"]))
    if promote and promoted:
        registry.set_production(production_record(manifest, production, uri, registry.name, reason))
    return {"version": version, "uri": uri, "promoted": bool(promote and promoted),
            "would_promote": promoted, "reason": reason if promote or not promoted else f"stored; {reason}",
            "production_version": version if promote and promoted else (production or {}).get("version"),
            "eval": manifest["eval"]}


def promote_version(params: dict, version: str, registry=None, reason: str = "manual promotion") -> dict:
    registry = registry or llm_registry(params)
    if version not in registry.list_versions():
        raise RegistryError(f"{version} is not in the LLM registry")
    with tempfile.TemporaryDirectory() as tmp:
        manifest = read_manifest(registry.fetch(version, tmp))
    production = registry.get_production()
    record = production_record(manifest, production, registry.uri(version), registry.name, reason)
    registry.set_production(record)
    return {"version": version, "promoted": True, "reason": reason, "production_version": version,
            "previous_version": record["previous_version"]}


def fetch(params: dict, version: str, dest, registry=None) -> dict:
    registry = registry or llm_registry(params)
    if version == "production":
        production = registry.get_production()
        if production is None:
            raise RegistryError("the LLM registry has no production model yet")
        version = production["version"]
    with tempfile.TemporaryDirectory() as tmp:
        return extract(registry.fetch(version, tmp), dest)


def write_decision(params: dict, decision: dict) -> None:
    path = Path(llm_settings(params)["decision_file"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(decision, indent=2, default=str) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", default="params.yaml")
    sub = parser.add_subparsers(dest="command", required=True)
    reg = sub.add_parser("register")
    reg.add_argument("--model-dir", required=True)
    reg.add_argument("--eval", required=True)
    reg.add_argument("--fairness")
    reg.add_argument("--card")
    reg.add_argument("--source", default="unknown")
    reg.add_argument("--version")
    reg.add_argument("--promote", action="store_true")
    pro = sub.add_parser("promote")
    pro.add_argument("--version", required=True)
    pro.add_argument("--reason", default="manual promotion")
    sub.add_parser("production")
    fet = sub.add_parser("fetch")
    fet.add_argument("--version", default="production")
    fet.add_argument("--dest", required=True)
    args = parser.parse_args(argv)
    params = load_params(args.params)
    try:
        if args.command == "register":
            decision = register(params, args.model_dir, args.eval, version=args.version, source=args.source,
                                fairness=args.fairness, card=args.card, promote=args.promote)
            write_decision(params, decision)
        elif args.command == "promote":
            decision = promote_version(params, check_version(args.version), reason=args.reason)
            write_decision(params, decision)
        elif args.command == "production":
            decision = llm_registry(params).get_production()
        else:
            decision = fetch(params, args.version, args.dest)
    except (RegistryError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(decision, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
