"""Score every swipe with the production denial model: data/scoring/swipe_risk.parquet.

    python -m nsh_pipeline.scoring.run --processed-dir data/processed --params params.yaml
    python -m nsh_pipeline.scoring.run --model-dir models/best --threshold 0.55   # local model, no registry

Model: the registry's production version (params.yaml -> registry; REGISTRY_BACKEND overrides), with the
threshold it was promoted with, so `risk_flag` matches the validation and bias gates. --model-dir scores
with a local model folder instead (threshold from --threshold, else 0.5).

Rows: every swipe, pended ones included, with the phase-2 features (modeling.features); a swipe missing a
feature (no medical plan, orphan member) cannot be scored and is left out (logged). Output columns
(the swipe_risk contract the semantic layer reads):

    swipe_id       string     joins to swipes
    risk_score     float64    predicted denial probability, 0-1
    risk_flag      bool       risk_score >= threshold
    model_version  string     registry version (or "local:<model_name>")
    scored_at      timestamp  UTC, one value per run
"""
from __future__ import annotations

import argparse
import json
import logging
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from nsh_pipeline.config import load_params
from nsh_pipeline.modeling.artifacts import load_model
from nsh_pipeline.modeling.dataset import FEATURE_COLUMNS
from nsh_pipeline.modeling.features import build_feature_frame, load_processed

logger = logging.getLogger(__name__)

OUTPUT_COLUMNS = ["swipe_id", "risk_score", "risk_flag", "model_version", "scored_at"]
DEFAULTS = {"out_dir": "data/scoring", "file": "swipe_risk.parquet"}


class ScoringError(RuntimeError):
    pass


def scoring_settings(params: dict) -> dict:
    return {**DEFAULTS, **(params.get("scoring") or {})}


def score_swipes(model, tables: dict[str, pd.DataFrame], threshold: float, model_version: str,
                 scored_at: datetime | None = None) -> pd.DataFrame:
    """swipe_risk rows (OUTPUT_COLUMNS) for every scorable swipe."""
    if not 0 < float(threshold) < 1:
        raise ScoringError(f"threshold must be in (0, 1), got {threshold}")
    frame = build_feature_frame(tables, decided_only=False)
    scores = np.asarray(model.predict_proba(frame[FEATURE_COLUMNS])[:, 1], dtype=float)
    stamp = pd.Timestamp(scored_at or datetime.now(timezone.utc)).tz_convert("UTC")
    out = pd.DataFrame({
        "swipe_id": frame["swipe_id"].astype(str).to_numpy(),
        "risk_score": scores,
        "risk_flag": scores >= float(threshold),
        "model_version": str(model_version),
        "scored_at": stamp,
    })
    skipped = len(tables["swipes"]) - len(out)
    if skipped:
        logger.info("Skipped %d of %d swipes with a missing feature", skipped, len(tables["swipes"]))
    return out[OUTPUT_COLUMNS]


def production_model(params: dict, registry=None, workdir=None):
    """(model, threshold, version) of the registry's production version."""
    from nsh_pipeline.registry.backends import make_registry
    from nsh_pipeline.registry.bundle import extract_bundle
    from nsh_pipeline.registry.decide import registry_settings

    registry = registry or make_registry(registry_settings(params))
    production = registry.get_production()
    if not production:
        raise ScoringError("No production model in the registry; run the pipeline (dvc repro register) first, "
                           "or pass --model-dir")
    if production.get("threshold") is None:
        raise ScoringError(f"Production record {production['version']} has no threshold")
    workdir = Path(workdir or tempfile.mkdtemp(prefix="nsh-scoring-"))
    bundle_dir = extract_bundle(registry.fetch(production["version"], workdir), workdir / "bundle")
    model, _ = load_model(bundle_dir / "model")
    return model, float(production["threshold"]), production["version"]


def run_scoring(params: dict, processed_dir="data/processed", out_dir=None, *, model_dir=None,
                threshold: float | None = None, registry=None, scored_at: datetime | None = None) -> dict:
    """Score, write swipe_risk.parquet, return a summary (also written as swipe_risk.json)."""
    settings = scoring_settings(params)
    if model_dir:
        model, metadata = load_model(model_dir)
        threshold = 0.5 if threshold is None else float(threshold)
        version = f"local:{metadata.get('model_name', Path(model_dir).name)}"
    else:
        model, production_threshold, version = production_model(params, registry)
        threshold = production_threshold if threshold is None else float(threshold)
    risk = score_swipes(model, load_processed(processed_dir), threshold, version, scored_at)
    out_dir = Path(out_dir or settings["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / settings["file"]
    risk.to_parquet(path, index=False)
    summary = {
        "path": str(path), "rows": len(risk), "model_version": version, "threshold": threshold,
        "flagged": int(risk["risk_flag"].sum()),
        "flag_rate": round(float(risk["risk_flag"].mean()), 4) if len(risk) else 0.0,
        "mean_risk": round(float(risk["risk_score"].mean()), 4) if len(risk) else None,
        "scored_at": risk["scored_at"].iloc[0].isoformat() if len(risk) else None,
    }
    (out_dir / "swipe_risk.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.info("Scored %d swipes with %s (threshold %.3f): %d flagged", len(risk), version, threshold,
                summary["flagged"])
    return summary


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--out-dir", default=None, help="default: params.yaml -> scoring.out_dir")
    parser.add_argument("--model-dir", default=None, help="score with this local model instead of the registry")
    parser.add_argument("--threshold", type=float, default=None, help="override the decision threshold")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    summary = run_scoring(load_params(args.params), args.processed_dir, args.out_dir, model_dir=args.model_dir,
                          threshold=args.threshold)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
