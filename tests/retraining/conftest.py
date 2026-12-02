"""Retraining fixtures: a feed period on disk, monitoring decisions, a recording alert, fake GitHub API."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from nsh_pipeline.modeling.dataset import SPLITS, load_split

TRAINING_SAMPLE_DIR = Path(__file__).parents[1] / "fixtures" / "training"
PERIOD = "2025-07"   # first month after the training data (reference date 2025-06-15)


def decision(retrain: bool = True, labels=1000, period: str = PERIOD, version: str = "v1") -> dict:
    """A monitoring decision in Raj's format (task assigner §2.4)."""
    return {"period": period, "model_version": version,
            "data_drift": {"drifted_features": ["amount_usd"] if retrain else [], "share_drifted": 0.1, "psi": {}},
            "performance": {"pr_auc": 0.18, "recall": 0.3, "precision": 0.2, "f1": 0.24, "labels_available": labels},
            "retrain": retrain, "reasons": ["pr_auc 0.18 < 0.20", "1 of 12 features drifted"] if retrain else []}


def write_decision(root, data: dict) -> Path:
    path = Path(root) / "reports" / "monitoring" / data["period"] / "decision.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def sample_window(through_period, out_dir=None):
    """Stand-in for stream.feed.build_latest_window: the sample training splits, returned as DataFrames."""
    return {name: load_split(name, TRAINING_SAMPLE_DIR) for name in SPLITS}


class Alerts:
    """Records every alert like utils.alerts.send_alert would send it."""

    def __init__(self):
        self.sent: list[tuple[str, str]] = []

    def __call__(self, title, body, details=None, env=None):
        self.sent.append((title, body))
        return ["email"]

    @property
    def titles(self) -> list[str]:
        return [title for title, _ in self.sent]


class FakeGitHub:
    """GitHub REST stand-in: dispatch returns `dispatch_status`; the deploy run completes with `conclusion`."""

    def __init__(self, dispatch_status: int = 204, conclusion: str | None = "success"):
        self.dispatch_status, self.conclusion = dispatch_status, conclusion
        self.calls: list[tuple[str, str, dict | None]] = []

    def __call__(self, method, url, token, payload=None):
        self.calls.append((method, url, payload))
        if method == "POST":
            return self.dispatch_status, {} if self.dispatch_status == 204 else {"message": "Unexpected inputs"}
        status = "completed" if self.conclusion else "in_progress"
        return 200, {"workflow_runs": [{"created_at": "2999-01-01T00:00:00Z", "status": status,
                                        "conclusion": self.conclusion,
                                        "html_url": "https://github.com/o/r/actions/runs/9"}]}


GITHUB_ENV = {"GITHUB_TOKEN": "t", "GITHUB_REPOSITORY": "o/r", "GITHUB_REF_NAME": "main"}


@pytest.fixture
def alerts():
    return Alerts()
