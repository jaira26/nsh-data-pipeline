"""The swipe-denial model behind /predict: the registry's production version and its decision threshold.

Loaded once at startup, in this order:
  1. `api.denial_model_dir` if set: a model folder (model.joblib + metadata.json) for local work; the
     threshold comes from the bias report next to it (reports/model/bias.json), else validation.json.
  2. otherwise the registry's production pointer (Hiral's registry: local folder or GCP Artifact Registry):
     the bundle of that version is fetched and unpacked, and the threshold is the one the production
     record carries (the selected model's threshold, chosen on validation with model_validation's policy).
No production model -> /predict answers 503 and /health reports denial_model: null.
"""
from __future__ import annotations

import json
import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from nsh_pipeline.modeling.artifacts import load_model
from nsh_pipeline.modeling.dataset import FEATURE_COLUMNS

logger = logging.getLogger(__name__)


class DenialModelUnavailable(RuntimeError):
    pass


@dataclass
class DenialModel:
    pipeline: object
    version: str
    threshold: float
    model_name: str | None
    source: str

    def info(self) -> dict:
        return {"version": self.version, "model_name": self.model_name, "threshold": self.threshold,
                "source": self.source}

    def schema(self) -> dict:
        """Numeric features, and the values each categorical feature was trained on (from the encoder)."""
        from nsh_pipeline.modeling.dataset import CATEGORICAL_FEATURES, NUMERIC_FEATURES

        categorical = {name: [] for name in CATEGORICAL_FEATURES}
        try:
            encoder = self.pipeline.named_steps["preprocess"].named_transformers_["categorical"].named_steps["one_hot"]
            categorical = {name: [str(v) for v in values] for name, values in zip(CATEGORICAL_FEATURES,
                                                                                    encoder.categories_)}
        except (AttributeError, KeyError):  # a model without the shared preprocessing: free-text categories
            pass
        return {"model_version": self.version, "threshold": self.threshold, "numeric": list(NUMERIC_FEATURES),
                "categorical": categorical}

    def predict(self, instances: list[dict]) -> list[dict]:
        """Denial probability and decision per swipe (input: FEATURE_COLUMNS only)."""
        frame = pd.DataFrame(instances)[FEATURE_COLUMNS]
        scores = np.asarray(self.pipeline.predict_proba(frame)[:, 1], dtype=float)
        return [{"denial_probability": round(float(s), 6), "predicted_denied": bool(s >= self.threshold)}
                for s in scores]


def _threshold_from_reports(reports_dir: Path, model_name: str | None) -> float | None:
    """The served model's threshold: bias.json (names the selected model), else a matching validation.json."""
    bias = reports_dir / "bias.json"
    if bias.exists():
        report = json.loads(bias.read_text(encoding="utf-8"))
        if report.get("threshold") is not None and report.get("selected_model") in (model_name, None):
            return float(report["threshold"])
    validation = reports_dir / "validation.json"
    if validation.exists():
        report = json.loads(validation.read_text(encoding="utf-8"))
        if report.get("threshold") is not None and report.get("model_name") in (model_name, None):
            return float(report["threshold"])
    return None


def from_model_dir(model_dir, reports_dir="reports/model", version: str | None = None) -> DenialModel:
    pipeline, metadata = load_model(model_dir)
    name = metadata.get("model_name")
    threshold = _threshold_from_reports(Path(reports_dir), name)
    if threshold is None:
        raise DenialModelUnavailable(f"No decision threshold for {name} in {reports_dir} (bias.json / validation.json)")
    return DenialModel(pipeline, version or f"local:{name}", threshold, name, f"dir:{model_dir}")


def from_registry(registry_settings: dict, cache_dir=None, env: dict | None = None) -> DenialModel:
    from nsh_pipeline.registry.backends import make_registry
    from nsh_pipeline.registry.bundle import extract_bundle

    registry = make_registry(registry_settings, env=env)
    record = registry.get_production()
    if not record:
        raise DenialModelUnavailable(f"The {registry.name} registry has no production model yet")
    cache_dir = Path(cache_dir or tempfile.mkdtemp(prefix="nsh-denial-model-"))
    bundle = registry.fetch(record["version"], cache_dir / "download")
    folder = extract_bundle(bundle, cache_dir / record["version"])
    pipeline, metadata = load_model(folder / "model")
    threshold = record.get("threshold")
    if threshold is None:
        threshold = _threshold_from_reports(folder / "reports", metadata.get("model_name"))
    if threshold is None:
        raise DenialModelUnavailable(f"Production version {record['version']} has no decision threshold")
    return DenialModel(pipeline, record["version"], float(threshold), record.get("model_name") or
                       metadata.get("model_name"), f"registry:{registry.name}")


def load_denial_model(settings: dict, params: dict) -> DenialModel | None:
    """The model /predict serves, or None (logged) when there is none yet."""
    try:
        if settings.get("denial_model_dir"):
            return from_model_dir(settings["denial_model_dir"], settings.get("denial_reports_dir", "reports/model"))
        return from_registry(params["registry"], settings.get("denial_model_cache"))
    except (DenialModelUnavailable, FileNotFoundError, KeyError) as error:
        logger.warning("/predict disabled: %s", error)
        return None
