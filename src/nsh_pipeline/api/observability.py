"""Audit log, Prometheus metrics and the answer cache.

Audit: one JSON line per /ask, /predict and /feedback request on the `nsh_pipeline.audit` logger (stdout;
Cloud Logging parses it on Cloud Run). It records who asked what and what ran, never result values
(task assigner 4.4): timestamp, request_id, user_id, role, question, status, sql_executed, row_count,
model, prompt_version, latency_ms.

Metrics: GET /metrics in the Prometheus text format, one registry per app (tests stay isolated).

Cache: answers keyed by question + role + client scope + engine/model/prompt/data version, kept for
`api.cache_ttl_seconds`. Only `ok` answers are cached; a clarification or refusal is always re-asked.
"""
from __future__ import annotations

import json
import logging
import time
from collections import OrderedDict
from datetime import datetime, timezone

from prometheus_client import CollectorRegistry, Counter, Histogram

AUDIT_LOGGER = "nsh_pipeline.audit"
AUDIT_FIELDS = ("timestamp", "event", "request_id", "user_id", "role", "question", "status", "sql_executed",
                "row_count", "model", "prompt_version", "latency_ms")

audit_logger = logging.getLogger(AUDIT_LOGGER)


def audit_line(event: str, user, **fields) -> dict:
    """Write one audit record (and return it). Unknown keys are dropped, so row values can never leak in."""
    record = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "event": event,
              "user_id": getattr(user, "user_id", None), "role": getattr(user, "role", None)}
    record.update({key: value for key, value in fields.items() if key in AUDIT_FIELDS})
    record = {key: record.get(key) for key in AUDIT_FIELDS}
    audit_logger.info(json.dumps(record, default=str))
    return record


class Metrics:
    """The API's Prometheus metrics, in their own registry."""

    def __init__(self):
        self.registry = CollectorRegistry()
        self.ask_requests = Counter("nsh_ask_requests", "Questions answered, by status", ["status"],
                                    registry=self.registry)
        self.ask_latency = Histogram("nsh_ask_latency_seconds", "End-to-end /ask latency", registry=self.registry,
                                     buckets=(0.1, 0.5, 1, 2, 5, 10, 20, 30, 60))
        self.cache_hits = Counter("nsh_ask_cache_hits", "Answers served from the cache", registry=self.registry)
        self.predict_requests = Counter("nsh_predict_requests", "/predict calls, by outcome", ["outcome"],
                                        registry=self.registry)
        self.predict_instances = Counter("nsh_predict_instances", "Swipes scored by /predict", registry=self.registry)
        self.feedback = Counter("nsh_feedback", "Thumbs up / down", ["rating"], registry=self.registry)


class AnswerCache:
    """A small time-limited LRU cache of /ask responses."""

    def __init__(self, ttl_seconds: float, max_entries: int, clock=time.monotonic):
        self.ttl, self.max_entries, self.clock = float(ttl_seconds), int(max_entries), clock
        self._items: OrderedDict = OrderedDict()

    def get(self, key):
        item = self._items.get(key)
        if item is None:
            return None
        stored_at, value = item
        if self.clock() - stored_at > self.ttl:
            del self._items[key]
            return None
        self._items.move_to_end(key)
        return value

    def put(self, key, value) -> None:
        if self.ttl <= 0 or self.max_entries <= 0:
            return
        self._items[key] = (self.clock(), value)
        self._items.move_to_end(key)
        while len(self._items) > self.max_entries:
            self._items.popitem(last=False)

    def __len__(self) -> int:
        return len(self._items)
