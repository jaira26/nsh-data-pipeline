"""Saved reports and feedback in Firestore, for Cloud Run (final phase, Hiral; docs/deployment.md).

Cloud Run instances are stateless and there can be up to three of them, so the local files
(`api.reports_file`, `api.feedback_file`) would be lost on restart and differ between instances. On Cloud Run
the API and the `run-due` job use these stores instead; they have the same methods as `ReportStore` and
`FeedbackStore`, so nothing else changes. Chosen with `API_STORE_BACKEND=firestore` (set by deploy/deploy.sh)
or `api.store_backend: firestore`.

    reports/<report id>   one document per saved report (the report dict, field by field)
    feedback/<auto id>    one document per thumbs up / down

Firestore's REST API through google-auth's AuthorizedSession: no extra client library in the image. Locally and
on Cloud Run the identity is Application Default Credentials (the runtime service account needs
roles/datastore.user, granted by deploy/setup.sh).
"""
from __future__ import annotations

import os
from urllib.parse import quote

API = "https://firestore.googleapis.com/v1"
SCOPES = ("https://www.googleapis.com/auth/datastore",)
PAGE_SIZE = 300
TIMEOUT_SECONDS = 10


def encode(value) -> dict:
    """Python value -> Firestore Value (REST JSON)."""
    if value is None:
        return {"nullValue": None}
    if isinstance(value, bool):
        return {"booleanValue": value}
    if isinstance(value, int):
        return {"integerValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    if isinstance(value, str):
        return {"stringValue": value}
    if isinstance(value, (list, tuple)):
        return {"arrayValue": {"values": [encode(v) for v in value]}}
    if isinstance(value, dict):
        return {"mapValue": {"fields": {str(k): encode(v) for k, v in value.items()}}}
    return {"stringValue": str(value)}


def decode(value: dict):
    """Firestore Value (REST JSON) -> Python value."""
    (kind, inner), = value.items()
    if kind == "nullValue":
        return None
    if kind == "integerValue":
        return int(inner)
    if kind == "arrayValue":
        return [decode(v) for v in (inner or {}).get("values", [])]
    if kind == "mapValue":
        return {k: decode(v) for k, v in (inner or {}).get("fields", {}).items()}
    return inner  # stringValue, booleanValue, doubleValue, timestampValue


def to_fields(data: dict) -> dict:
    return {str(k): encode(v) for k, v in data.items()}


def from_document(document: dict) -> dict:
    return {k: decode(v) for k, v in (document.get("fields") or {}).items()}


class Firestore:
    """The few document calls the stores need: get, put (create or replace), add, delete, list."""

    def __init__(self, project: str | None = None, database: str = "(default)", session=None):
        if session is None or not project:  # pragma: no cover - needs Google credentials
            import google.auth
            from google.auth.transport.requests import AuthorizedSession

            credentials, default_project = google.auth.default(scopes=list(SCOPES))
            session = session or AuthorizedSession(credentials)
            project = project or os.environ.get("GCP_PROJECT_ID") or default_project
        if not project:
            raise ValueError("Firestore needs a project: set GCP_PROJECT_ID or api.firestore_project")
        self.session = session
        self.root = f"{API}/projects/{project}/databases/{quote(database, safe='()')}/documents"

    def _url(self, collection: str, doc_id: str | None = None) -> str:
        return f"{self.root}/{quote(collection)}" + (f"/{quote(doc_id, safe='')}" if doc_id else "")

    def get(self, collection: str, doc_id: str) -> dict | None:
        response = self.session.get(self._url(collection, doc_id), timeout=TIMEOUT_SECONDS)
        if response.status_code == 404:
            return None
        response.raise_for_status()
        return from_document(response.json())

    def put(self, collection: str, doc_id: str, data: dict) -> None:
        response = self.session.patch(self._url(collection, doc_id), json={"fields": to_fields(data)},
                                      timeout=TIMEOUT_SECONDS)
        response.raise_for_status()

    def add(self, collection: str, data: dict) -> None:
        response = self.session.post(self._url(collection), json={"fields": to_fields(data)},
                                     timeout=TIMEOUT_SECONDS)
        response.raise_for_status()

    def delete(self, collection: str, doc_id: str) -> bool:
        if self.get(collection, doc_id) is None:
            return False
        response = self.session.delete(self._url(collection, doc_id), timeout=TIMEOUT_SECONDS)
        response.raise_for_status()
        return True

    def list(self, collection: str) -> list[dict]:
        documents, token = [], None
        while True:
            params = {"pageSize": PAGE_SIZE, **({"pageToken": token} if token else {})}
            response = self.session.get(self._url(collection), params=params, timeout=TIMEOUT_SECONDS)
            response.raise_for_status()
            body = response.json()
            documents += [from_document(d) for d in body.get("documents") or []]
            token = body.get("nextPageToken")
            if not token:
                return documents


class FirestoreReportStore:
    """ReportStore on Firestore: one document per report, id = report id."""

    def __init__(self, client: Firestore, collection: str = "reports"):
        self.client, self.collection = client, collection

    def list(self, owner: str | None = None) -> list[dict]:
        reports = sorted(self.client.list(self.collection), key=lambda r: r.get("created_at") or "")
        return [r for r in reports if owner is None or r.get("owner") == owner]

    def get(self, report_id: str) -> dict | None:
        return self.client.get(self.collection, report_id)

    def save(self, report: dict) -> dict:
        self.client.put(self.collection, report["id"], report)
        return report

    def delete(self, report_id: str) -> bool:
        return self.client.delete(self.collection, report_id)


class FirestoreFeedbackStore:
    """FeedbackStore on Firestore: one document per thumbs up / down (automatic id)."""

    def __init__(self, client: Firestore, collection: str = "feedback"):
        self.client, self.collection = client, collection

    def add(self, record: dict) -> None:
        self.client.add(self.collection, record)
