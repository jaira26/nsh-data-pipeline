"""Firestore stores (Cloud Run): value encoding, the REST calls, and the same behaviour as the local stores."""
from datetime import datetime, timezone

import pytest

from nsh_pipeline.api import firestore
from nsh_pipeline.api.app import FeedbackStore, default_stores
from nsh_pipeline.api.firestore import (
    Firestore, FirestoreFeedbackStore, FirestoreReportStore, decode, encode, from_document, to_fields,
)
from nsh_pipeline.api.reports import ReportStore, new_report, run_due


class Response:
    def __init__(self, status_code=200, body=None):
        self.status_code, self._body = status_code, body or {}

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeSession:
    """Just enough of Firestore's REST API: documents under <root>/<collection>/<id>."""

    def __init__(self, page_size=2):
        self.docs: dict[str, dict] = {}
        self.page_size = page_size
        self.calls = []
        self.auto = 0

    def _split(self, url):
        path = url.split("/documents/", 1)[1]
        return path.split("/", 1) if "/" in path else (path, None)

    def get(self, url, params=None, timeout=None):
        self.calls.append(("GET", url, params))
        collection, doc_id = self._split(url)
        if doc_id:
            key = f"{collection}/{doc_id}"
            return Response(200, self.docs[key]) if key in self.docs else Response(404)
        names = sorted(k for k in self.docs if k.startswith(collection + "/"))
        start = int((params or {}).get("pageToken") or 0)
        page = names[start:start + self.page_size]
        body = {"documents": [self.docs[k] for k in page]} if page else {}
        if start + self.page_size < len(names):
            body["nextPageToken"] = str(start + self.page_size)
        return Response(200, body)

    def patch(self, url, json=None, timeout=None):
        self.calls.append(("PATCH", url, None))
        collection, doc_id = self._split(url)
        self.docs[f"{collection}/{doc_id}"] = {"name": url, **json}
        return Response(200, json)

    def post(self, url, json=None, timeout=None):
        self.calls.append(("POST", url, None))
        collection, _ = self._split(url)
        self.auto += 1
        self.docs[f"{collection}/auto{self.auto:04d}"] = {"name": url, **json}
        return Response(200, json)

    def delete(self, url, timeout=None):
        self.calls.append(("DELETE", url, None))
        collection, doc_id = self._split(url)
        self.docs.pop(f"{collection}/{doc_id}", None)
        return Response(200)


@pytest.fixture
def session():
    return FakeSession()


@pytest.fixture
def client(session):
    return Firestore(project="demo-project", session=session)


REPORT = {"id": "abc123", "owner": "analyst@example.com", "role": "internal", "name": "MLR", "question": "q?",
          "sql": "select 1", "chart": {"type": "bar", "x": "month", "y": ["mlr", "pmpm"]},
          "created_at": "2026-12-06T01:00:00+00:00", "last_run_at": None, "last_status": None,
          "schedule": {"frequency": "weekly", "weekday": 0, "hour_utc": 7, "recipients": ["a@example.com"],
                       "active": True, "ratio": 0.5}}


def test_encode_decode_round_trip():
    assert from_document({"fields": to_fields(REPORT)}) == REPORT
    assert encode(3) == {"integerValue": "3"}           # Firestore sends integers as strings
    assert decode({"integerValue": "3"}) == 3
    assert encode(True) == {"booleanValue": True}       # bool before int
    assert decode({"arrayValue": {}}) == [] and decode({"mapValue": {}}) == {}


def test_document_urls(client, session):
    client.put("reports", "abc123", {"a": 1})
    assert session.calls[-1] == (
        "PATCH", "https://firestore.googleapis.com/v1/projects/demo-project/databases/(default)/documents/reports/abc123",
        None)


def test_report_store_matches_the_local_store(client, tmp_path):
    stores = [FirestoreReportStore(client), ReportStore(tmp_path / "reports.json")]
    for store in stores:
        mine = new_report("analyst@example.com", "internal", "Mine", "q1", "select 1", None)
        theirs = new_report("broker.north@example.com", "broker", "Theirs", "q2", "select 2", {"type": "line"})
        store.save(mine)
        store.save(theirs)
        assert store.get(mine["id"]) == mine
        assert store.get("missing") is None
        assert [r["id"] for r in store.list(owner="analyst@example.com")] == [mine["id"]]
        assert {r["id"] for r in store.list()} == {mine["id"], theirs["id"]}
        store.save({**mine, "name": "Renamed"})                      # save replaces
        assert store.get(mine["id"])["name"] == "Renamed"
        assert len(store.list()) == 2
        assert store.delete(mine["id"]) is True
        assert store.delete(mine["id"]) is False
        assert [r["id"] for r in store.list()] == [theirs["id"]]


def test_list_reads_every_page(client, session):
    store = FirestoreReportStore(client)
    for i in range(5):
        store.save({**REPORT, "id": f"r{i}", "created_at": f"2026-12-0{i + 1}T00:00:00+00:00"})
    assert [r["id"] for r in store.list()] == ["r0", "r1", "r2", "r3", "r4"]
    assert sum(1 for c in session.calls if c[0] == "GET" and c[2]) == 3   # 2 + 2 + 1


def test_feedback_store_adds_a_document(client, session):
    FirestoreFeedbackStore(client).add({"request_id": "x", "rating": "up", "user": "analyst@example.com"})
    (key, doc), = session.docs.items()
    assert key.startswith("feedback/") and from_document(doc)["rating"] == "up"


def test_run_due_works_on_firestore(client):
    store = FirestoreReportStore(client)
    report = {**REPORT, "schedule": {"frequency": "daily", "hour_utc": 0, "recipients": []}}
    store.save(report)
    sent = []
    runs = run_due(store, lambda r: {"status": "ok", "summary": "s", "columns": ["a"], "rows": [[1]]},
                   now=datetime(2026, 12, 8, tzinfo=timezone.utc), send=lambda *a, **k: sent.append(a) or True)
    assert [r["report_id"] for r in runs] == ["abc123"] and sent
    assert store.get("abc123")["last_status"] == "ok"


def test_errors_are_raised(client, session):
    session.get = lambda *a, **k: Response(500)
    with pytest.raises(RuntimeError):
        client.get("reports", "x")


def test_default_stores_picks_the_backend(tmp_path, monkeypatch):
    settings = {"feedback_file": tmp_path / "f.jsonl", "reports_file": tmp_path / "r.json",
                "store_backend": "local", "firestore_database": "(default)", "firestore_project": "demo-project"}
    feedback, reports = default_stores(settings, env={})
    assert isinstance(feedback, FeedbackStore) and isinstance(reports, ReportStore)

    monkeypatch.setattr(firestore, "Firestore", lambda project, database: Firestore(project, database, FakeSession()))
    feedback, reports = default_stores(settings, env={"API_STORE_BACKEND": "firestore"})
    assert isinstance(feedback, FirestoreFeedbackStore) and isinstance(reports, FirestoreReportStore)

    with pytest.raises(ValueError):
        default_stores({**settings, "store_backend": "redis"}, env={})
